from __future__ import annotations

import logging
import math
import os
import threading
import time
from concurrent.futures import Future
from queue import Empty, Queue

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.storage.mooncake_store.compat import (
    disable_dfs_prefetch,
    supports_feature,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    DFS_BATCH_GET_TIMEOUT,
)
from sglang.srt.mem_cache.unified_cache.linker_fault_injection import (
    arm_load_failure_injection,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinker,
)
from sglang.srt.observability.metrics_collector import (
    STAT_LOGGER_ROLE_STORAGE,
    StorageMetricsCollector,
    resolve_collector_class,
)
from sglang.srt.runtime_context import get_memory, get_model
from sglang.srt.utils import freeze_gc, get_device_module

logger = logging.getLogger(__name__)
device_module = get_device_module()


def _host_prefetch_outcome(results: list[int], expected: int) -> str:
    if len(results) != expected:
        return "failed"
    if all(result == 0 for result in results):
        return "dfs_prefetched"
    # Native prefetch returns NO_AVAILABLE_HANDLE (-200) when its arena cannot
    # be allocated. This leaves the prepared session usable for on-demand reads.
    if all(result in {0, -200} for result in results):
        return "metadata_ready"
    return "failed"


def _get_mooncake_storage_metrics_dp_rank(server_args, params) -> int:
    if getattr(server_args, "enable_dp_attention", False):
        from sglang.srt.layers.dp_attention import get_attention_dp_rank

        return get_attention_dp_rank()
    return getattr(params, "dp_rank", None) or 0


def _storage_suffix(
    *, rank_replicated: bool, tp_rank: int, attn_cp_rank: int, pp_rank: int
) -> str:
    parts = []
    if not rank_replicated:
        parts.append(f"tp{tp_rank}")
    parts.extend((f"cp{attn_cp_rank}", f"pp{pp_rank}"))
    return "_".join(parts)


def _session_refresh_age_config() -> float:
    """Refresh-skip age in seconds from the environment.

    The master's TTL is not visible to the client, so the deployment declares
    it; an age that would not leave any of that TTL disables skipping.
    """
    age_s = float(os.environ.get("SGLANG_MOONCAKE_SESSION_REFRESH_AGE_S", "0") or 0)
    lease_ttl_s = float(os.environ.get("SGLANG_MOONCAKE_LEASE_TTL_S", "10") or 10)
    if not math.isfinite(age_s) or age_s < 0:
        raise ValueError(
            "SGLANG_MOONCAKE_SESSION_REFRESH_AGE_S must be a finite value >= 0"
        )
    if not math.isfinite(lease_ttl_s) or lease_ttl_s <= 0:
        raise ValueError("SGLANG_MOONCAKE_LEASE_TTL_S must be a finite value > 0")
    if age_s >= lease_ttl_s:
        logger.warning(
            "SGLANG_MOONCAKE_SESSION_REFRESH_AGE_S=%.3f is not below the lease "
            "TTL %.3f s; disabling refresh skipping",
            age_s,
            lease_ttl_s,
        )
        age_s = 0.0
    return age_s


class LayerWiseLoadCounter:
    """CPU completion counter compatible with KV pools' layer wait hook."""

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.producer_index = -1
        self.consumer_index = -1
        self.futures: dict[int, list[Future]] = {}
        # Batch indices already logged: one line per failed load, not per layer.
        self.reported: set[int] = set()

    def update_producer(self) -> int:
        self.producer_index += 1
        self.futures[self.producer_index] = [Future() for _ in range(self.num_layers)]
        return self.producer_index

    def set_consumer(self, index: int) -> None:
        self.consumer_index = index

    def complete(self, index: int, layer: int) -> None:
        self.futures[index][layer].set_result(None)

    def fail(self, index: int, error: BaseException) -> None:
        # A private copy, because wait_until clears the traceback of what it
        # catches and the caller still needs its own exception for the
        # logger.exception() that follows.
        failure = RuntimeError(f"{type(error).__name__}: {error}")
        for future in self.futures.get(index, ()):
            if not future.done():
                future.set_exception(failure)

    def wait_until(self, threshold: int) -> None:
        index = self.consumer_index
        futures = self.futures.get(index)
        if futures is None:
            return
        try:
            futures[threshold].result()
        except BaseException as error:
            # Never raise: this runs inside the model forward, where nothing
            # catches before the scheduler's top-level handler and the whole
            # engine goes down. The failure travels out through
            # pop_completed_load(), which aborts the affected requests.
            if index not in self.reported:
                self.reported.add(index)
                logger.error(
                    "Mooncake layer-wise KV load failed for batch %d; affected "
                    "requests will be aborted after this forward: %s",
                    index,
                    error,
                )
            # Every layer re-raises this same exception object, and each
            # appended traceback entry roots a frame chain that pins that
            # layer's activations: +31.9 GiB on one faulted 61-layer forward at
            # --chunked-prefill-size 2048, until the engine OOMed. Nothing
            # reads the traceback.
            error.__traceback__ = None
        finally:
            if threshold == self.num_layers - 1:
                self.futures.pop(index, None)
                self.reported.discard(index)

    def reset(self) -> None:
        self.producer_index = -1
        self.consumer_index = -1
        self.futures.clear()
        self.reported.clear()


class MooncakeDirectLinker(UnifiedCacheLinker):
    def __init__(
        self,
        server_args,
        params: CacheInitParams,
        *,
        components,
        storage=None,
    ):
        self.host_prefetch_enabled = bool(
            getattr(
                server_args,
                "mooncake_enable_waiting_queue_dfs_prefetch",
                False,
            )
        )
        if self.host_prefetch_enabled and (
            server_args.schedule_policy != "fcfs"
            or server_args.disaggregation_mode not in ("null", "prefill")
            or params.pp_size != 1
        ):
            self.host_prefetch_enabled = False
            logger.warning(
                "Waiting-queue DFS prefetch disabled: requires FCFS scheduling, "
                "a prefill or non-disaggregated role, and pp_size=1."
            )
        self.page_size = params.page_size
        self.enable_page_wise_load = server_args.mooncake_enable_page_wise_load
        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        self.pool_group = resolve_hybrid_device_pool_group(
            kvcache=kvcache,
            page_size=self.page_size,
            params=params,
            components=components,
        )
        self.pools = self.pool_group.entry_map
        self.num_layers = self.pool_group.num_layers
        self._load_revalidation_groups = ()
        if self.pool_group.storage_layout_tag:
            self._load_revalidation_groups = tuple(
                group
                for group in (params.attn_cp_cache_group, params.attn_tp_cache_group)
                if group is not None
                and torch.distributed.get_world_size(group=group) > 1
            )

        tp_rank = 0
        tp_size = server_args.tp_size
        tp_group = params.attn_tp_cache_group or params.tp_cache_group
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            tp_rank = torch.distributed.get_rank(group=tp_group)
            tp_size = torch.distributed.get_world_size(group=tp_group)
        rank_replicated = self.pool_group.rank_replicated
        self.offload_owner = not rank_replicated or tp_rank == 0
        self.tp_rank = tp_rank
        memory_config = get_memory()
        raw_config = memory_config.unified_cache_external_linker_config
        if raw_config is None:
            raw_config = memory_config.hicache_storage_backend_extra_config
        extra_config, *_ = HybridCacheController.parse_storage_backend_extra_config(
            raw_config
        )
        storage_config = HiCacheStorageConfig(
            tp_rank=tp_rank,
            tp_size=tp_size,
            pp_rank=params.pp_rank,
            pp_size=params.pp_size,
            attn_cp_rank=params.attn_cp_rank,
            attn_cp_size=params.attn_cp_size,
            is_mla_model=rank_replicated,
            enable_storage_metrics=False,
            is_page_first_layout=False,
            model_name=get_model().model_path,
            extra_config=extra_config,
            dp_rank=getattr(params, "dp_rank", None),
        )
        if storage is None:
            from sglang.srt.mem_cache.storage.mooncake_store.dfs_health import (
                resolve_dfs_health_config,
            )
            from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                MooncakeStore,
            )

            self.storage = MooncakeStore(
                storage_config,
                mem_pool=None,
                enable_client_http_server=params.enable_metrics,
                enable_dfs_prefetch=self.host_prefetch_enabled,
                dfs_health_config=resolve_dfs_health_config(server_args=server_args),
            )
        else:
            self.storage = storage
        self.storage.mem_pool_host = self.pool_group
        self.storage.registered_pools = self.pools
        storage_suffix = _storage_suffix(
            rank_replicated=rank_replicated,
            tp_rank=tp_rank,
            attn_cp_rank=params.attn_cp_rank,
            pp_rank=params.pp_rank,
        )
        if self.pool_group.storage_layout_tag:
            storage_suffix = f"{self.pool_group.storage_layout_tag}_{storage_suffix}"
        self.storage.mla_suffix = storage_suffix
        self.storage.mha_suffix = storage_suffix
        logger.info(
            "Mooncake direct linker storage topology: "
            "rank_replicated=%s, tp_rank=%d/%d, offload_owner=%s, suffix=%s",
            rank_replicated,
            tp_rank,
            tp_size,
            self.offload_owner,
            storage_suffix,
        )
        self.read_layout_enabled = supports_feature(self.storage.store, "read_layout")
        self.prepared_read_layout_enabled = (
            self.read_layout_enabled
            and supports_feature(self.storage.store, "prepared_read_layout")
        )
        # Skip the admission-time lease refresh of a prefetched request whose
        # oldest session key was leased less than this many seconds ago. The
        # master never evicts a leased object, so the refresh only buys lease
        # time; 0 keeps the refresh unconditional. Must leave enough of the
        # deployment's lease TTL to cover admission through load completion.
        if self.host_prefetch_enabled:
            self.session_refresh_age_s = _session_refresh_age_config()
            self._disable_refresh_skip_for_groups()
            self.host_prefetch_limit = int(
                getattr(
                    server_args, "mooncake_waiting_queue_dfs_prefetch_max_requests", 8
                )
            )
            self.host_prefetch_worker_count = int(
                getattr(server_args, "mooncake_waiting_queue_dfs_prefetch_workers", 2)
            )
            if self.host_prefetch_limit <= 0:
                raise ValueError(
                    "--mooncake-waiting-queue-dfs-prefetch-max-requests must be "
                    f"positive, got {self.host_prefetch_limit}."
                )
            if self.host_prefetch_worker_count <= 0:
                raise ValueError(
                    "--mooncake-waiting-queue-dfs-prefetch-workers must be "
                    f"positive, got {self.host_prefetch_worker_count}."
                )
            self.host_prefetch_worker_count = min(
                self.host_prefetch_worker_count, self.host_prefetch_limit
            )
        prefetch_enabled = self._resolve_host_prefetch_enabled(
            params, requested=self.host_prefetch_enabled
        )
        if self.host_prefetch_enabled and not prefetch_enabled:
            self.disable_waiting_queue_prefetch()
        self.host_prefetch_enabled = prefetch_enabled

        self.storage_metrics_collector = None
        if params.enable_metrics:
            labels = {
                "storage_backend": "mooncake_direct",
                "tp_rank": tp_rank,
                "dp_rank": _get_mooncake_storage_metrics_dp_rank(server_args, params),
                "pp_rank": params.pp_rank,
                "pp_size": params.pp_size,
                "attn_cp_rank": params.attn_cp_rank,
                "attn_cp_size": params.attn_cp_size,
            }
            if server_args.extra_metric_labels:
                labels.update(server_args.extra_metric_labels)
            collector_cls = resolve_collector_class(
                server_args, STAT_LOGGER_ROLE_STORAGE, StorageMetricsCollector
            )
            self.storage_metrics_collector = collector_cls(labels=labels)

        self.register_buffers()
        self.layer_done_counter = LayerWiseLoadCounter(self.num_layers)
        if PoolName.MAMBA in self.pools:
            params.req_to_token_pool.register_layer_transfer_counter(
                self.layer_done_counter
            )
        self.pending_loads: dict[str, list[PoolTransfer]] = {}
        self.pending_load_tokens: dict[str, int] = {}
        self.pending_load_started: dict[str, float] = {}
        self.gc_frozen = False
        self.load_queue: Queue[
            tuple[int, dict[str, list[PoolTransfer]], object] | None
        ] = Queue()
        # (rids, success) per started load batch. Pushed from a finally so a
        # failed batch still releases the tree-side locks it pinned.
        self.completed_loads: Queue[tuple[list[str], bool]] = Queue()
        self.offload_queue: Queue[
            tuple[list[PoolTransfer], int, float, object] | None
        ] = Queue()
        self.offload_results: Queue[bool] = Queue()
        self.stats = {"lookup": 0, "load": 0, "offload": 0}
        self.load_thread = threading.Thread(
            target=self.load_thread_func,
            daemon=True,
            name=f"mooncake-load-tp{tp_rank}",
        )
        self.load_thread.start()
        self.host_prefetch_threads: list[threading.Thread] = []
        if self.host_prefetch_enabled:
            self.prepared_load_sessions: dict[str, list[str]] = {}
            self.session_refcounts: dict[str, int] = {}
            self.session_sources: dict[str, str] = {}
            # Conservative base of the RPC that last granted a read lease.
            self.session_lease_base: dict[str, float] = {}
            self.session_lock = threading.Lock()
            self.host_prefetch_lock = threading.Lock()
            self.host_prefetch_entries: dict[str, dict[str, object]] = {}
            self.host_prefetch_generation = 0
            self.host_prefetch_queue: Queue[tuple[str, list[PoolTransfer]] | None] = (
                Queue()
            )
            for worker_id in range(self.host_prefetch_worker_count):
                thread = threading.Thread(
                    target=self.host_prefetch_thread_func,
                    daemon=True,
                    name=f"mooncake-host-prefetch-tp{tp_rank}-{worker_id}",
                )
                self.host_prefetch_threads.append(thread)
                thread.start()
        self.offload_thread = threading.Thread(
            target=self.offload_thread_func,
            daemon=True,
            name=f"mooncake-offload-tp{tp_rank}",
        )
        self.offload_thread.start()

    # Defaults for instances built without __init__ (unit-test fixtures).
    session_refresh_age_s = 0.0

    def _disable_refresh_skip_for_groups(self) -> None:
        group_semantics = getattr(self.storage, "_can_use_group_semantics", None)
        if (
            self.session_refresh_age_s > 0
            and callable(group_semantics)
            and group_semantics()
        ):
            # A grouped object's lease is only extended once half of it is
            # left, yet every reply reports the full TTL: the client-side
            # deadline can run up to TTL/2 past the master's.
            logger.warning(
                "SGLANG_MOONCAKE_SESSION_REFRESH_AGE_S is ignored with Mooncake "
                "group semantics"
            )
            self.session_refresh_age_s = 0.0

    def _lease_bases(self) -> dict[str, float]:
        bases = getattr(self, "session_lease_base", None)
        if bases is None:
            bases = self.session_lease_base = {}
        return bases

    def _local_host_prefetch_capability(self, requested: bool) -> tuple[bool, str]:
        """Return whether this rank can run waiting-queue DFS prefetch."""
        if not requested:
            return False, "disabled by --mooncake-enable-waiting-queue-dfs-prefetch"
        store = self.storage.store
        missing = [
            name
            for name in (
                "batch_get_session_start_with_sources",
                "batch_get_session_prefetch",
                "batch_get_session_refresh",
                "dfs_prefetch_arena_available",
                "disable_dfs_prefetch",
            )
            if not callable(getattr(store, name, None))
        ]
        if missing:
            return False, "Mooncake package lacks " + ", ".join(missing)
        if not supports_feature(store, "dfs_prefetch"):
            return False, "Mooncake client mode does not support waiting-queue prefetch"
        try:
            if store.dfs_prefetch_arena_available():
                return True, "ready"
            status = getattr(store, "dfs_prefetch_arena_status", None)
            reason = status() if callable(status) else "unavailable"
        except Exception as exc:
            reason = f"arena query failed: {exc!r}"
        return False, (
            f"DFS prefetch arena unavailable ({reason}); set "
            "MC_STORE_DFS_PREFETCH_ARENA_SIZE_BYTES on prefill"
        )

    def _resolve_host_prefetch_enabled(
        self, params: CacheInitParams, *, requested: bool
    ) -> bool:
        """Agree on waiting-queue prefetch once, before any worker starts.

        Every rank that builds this linker takes part unconditionally, so the
        scheduler's per-request prefetch collectives are entered by all ranks
        or by none. The groups and their order match
        ``UnifiedRadixCache._all_reduce_attn_groups``.
        """
        local_ok, reason = self._local_host_prefetch_capability(requested)
        verdict = torch.tensor([int(local_ok)], dtype=torch.int)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            reduced = False
            for group in (params.attn_cp_cache_group, params.attn_tp_cache_group):
                if (
                    group is not None
                    and torch.distributed.get_world_size(group=group) > 1
                ):
                    torch.distributed.all_reduce(
                        verdict, op=torch.distributed.ReduceOp.MIN, group=group
                    )
                    reduced = True
            tp_group = params.tp_cache_group
            if (
                not reduced
                and tp_group is not None
                and torch.distributed.get_world_size(group=tp_group) > 1
            ):
                torch.distributed.all_reduce(
                    verdict, op=torch.distributed.ReduceOp.MIN, group=tp_group
                )
        enabled = bool(verdict.item())
        if requested and not enabled:
            logger.warning(
                "Mooncake waiting-queue DFS prefetch disabled on all ranks; "
                "local status: %s (if ready, another rank is unavailable)",
                reason,
            )
        elif enabled:
            logger.info("Mooncake waiting-queue DFS prefetch enabled")
        return enabled

    def waiting_queue_prefetch_enabled(self) -> bool:
        return self.host_prefetch_enabled

    def get_local_dfs_health_policy(self) -> tuple[bool, bool] | None:
        return self.storage.get_local_dfs_health_policy()

    def apply_dfs_health_policy(self, allow_read: bool, allow_write: bool) -> None:
        self.storage.apply_dfs_health_policy(allow_read, allow_write)

    def _report_dfs_operation_timeout(self, capability: str, error: int) -> None:
        self.storage._report_dfs_operation_timeout(capability, error)

    def _report_dfs_read_results(self, results) -> None:
        # Admission backpressure (-1608) does not establish a DFS failure.
        if results is not None and not isinstance(results, int):
            if DFS_BATCH_GET_TIMEOUT in results:
                self._report_dfs_operation_timeout("read", DFS_BATCH_GET_TIMEOUT)

    def _dfs_read_policy_allows_read(self) -> bool:
        getter = getattr(self.storage, "get_local_dfs_health_policy", None)
        if not callable(getter):
            return True
        policy = getter()
        return policy is None or (bool(policy[0]) and bool(policy[1]))

    def _reselect_load_sessions_if_needed(self, keys: list[str]) -> None:
        """Move borrowed sessions off DFS after read policy closes."""
        if not self.host_prefetch_enabled or self._dfs_read_policy_allows_read():
            return

        if not keys:
            return

        with self.session_lock:
            try:
                results, sources = (
                    self.storage.store.batch_get_session_start_with_sources(keys)
                )
                results = list(results)
                sources = list(sources)
            except Exception as error:
                raise RuntimeError(
                    "Mooncake load failed to reselect sessions after DFS "
                    "read policy was disabled"
                ) from error

            all_memory = len(sources) == len(keys) and all(
                str(source).lower() == "memory" for source in sources
            )
            if (
                len(results) != len(keys)
                or any(result != 0 for result in results)
                or not all_memory
            ):
                raise RuntimeError(
                    "Mooncake load has no usable memory replica after DFS "
                    "read policy was disabled: "
                    f"results={results}, sources={sources}"
                )

            lease_base = time.monotonic()
            bases = self._lease_bases()
            for index, key in enumerate(keys):
                if key not in self.session_refcounts:
                    continue
                source = sources[index] if index < len(sources) else "memory"
                self.session_sources[key] = str(source).lower()
                bases[key] = lease_base

            logger.warning(
                "Mooncake load reselected %d borrowed session key(s) to "
                "memory because DFS reads are disabled",
                len(keys),
            )

    def disable_waiting_queue_prefetch(self) -> None:
        # Startup only, before any request or prefetch submission. Keep the
        # native client and its pinned arena consistent with the final switch.
        disable_dfs_prefetch(self.storage.store)
        self.host_prefetch_enabled = False

    def register_buffers(self) -> None:
        seen = set()
        for pool in self.pools.values():
            for buffer in pool.get_hybrid_pool_buffer():
                storage = buffer.untyped_storage()
                allocation = (int(storage.data_ptr()), int(storage.nbytes()))
                if allocation in seen:
                    continue
                seen.add(allocation)
                result = self.storage.store.register_buffer(*allocation)
                if result not in (0, None):
                    raise RuntimeError(
                        "Failed to register GPU KV buffer with Mooncake, "
                        f"error code: {result}."
                    )

    def lookup(self, rid: str, transfers: list[PoolTransfer]) -> list[int]:
        expanded = self.pool_group.resolve_transfers(transfers)
        if not expanded:
            return []
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        page_keys = list(kv.keys)
        if not page_keys:
            return []
        # Every PP stage checks every PP shard. The wrapper's existing TP/CP
        # reduction then selects a boundary that all ranks can restore.
        result = self.storage.batch_exists_v2(page_keys, expanded, query_all_pp=True)
        restorable = result.restorable_prefix_pages or []
        self.stats["lookup"] += 1
        if restorable:
            logger.info(
                "Mooncake direct linker lookup hit: rid=%s pages=%d candidates=%d",
                rid,
                restorable[-1],
                len(restorable),
            )
        return restorable

    def revalidate_load(self, transfers: list[PoolTransfer]) -> bool:
        try:
            valid = self._revalidate_load_local(transfers)
        except BaseException:
            logger.exception("Mooncake direct linker load revalidation error")
            valid = False
        groups = getattr(self, "_load_revalidation_groups", ())
        if groups:
            # LayerSplit shards can be evicted independently after lookup.
            # All CP ranks must either restore or recompute the same prefix.
            verdict = torch.tensor([int(valid)], dtype=torch.int)
            for group in groups:
                torch.distributed.all_reduce(
                    verdict, op=torch.distributed.ReduceOp.MIN, group=group
                )
            valid = bool(verdict.item())
        return valid

    def _revalidate_load_local(self, transfers: list[PoolTransfer]) -> bool:
        """Re-check remote existence before the scheduler commits device
        slots to the async layer-wise load.

        The match-time lookup and ``batch_get_session_start`` can be minutes
        apart; master-side memory-watermark eviction in that window expires
        replicas and would fail the layer-wise load fatally. Re-checking here
        lets the caller degrade the request to a plain cache miss instead.

        Errors fail closed so a failed session check cannot be admitted again.
        """
        resolved = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not resolved:
            return True
        key_strs: list[str] = []
        for transfer in resolved:
            component_keys, _ = self.storage._get_hybrid_page_component_keys(
                list(transfer.keys), transfer
            )
            key_strs.extend(self.storage._tag_keys(component_keys))
        if not key_strs:
            return True
        exist = self.storage._batch_exist(key_strs)
        if len(exist) != len(key_strs):
            return False
        missing = [key for key, state in zip(key_strs, exist) if state != 1]
        if missing:
            logger.warning(
                "Mooncake direct linker load revalidation failed: "
                "missing=%d/%d keys (master eviction race), "
                "degrading request to cache miss",
                len(missing),
                len(key_strs),
            )
            failed_get_cache = getattr(self.storage, "failed_get_cache", None)
            if failed_get_cache is not None:
                failed_get_cache.update_batch([], missing)
            return False
        return True

    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        # Query establishes a boundary at which every component is restorable;
        # insert then removes pages already resident in L1. Loading is therefore
        # intentionally partial and may contain only a side pool such as SWA.
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not expanded:
            return False
        if rid in self.pending_loads:
            raise RuntimeError(f"Mooncake load for rid={rid} is already queued.")
        self.pending_loads[rid] = expanded
        if self.host_prefetch_enabled:
            with self.host_prefetch_lock:
                entry = self.host_prefetch_entries.get(rid)
                if entry is not None and entry.get("state") == "claimed":
                    entry["state"] = "loading"
        logical_pages = {
            page_key for transfer in expanded for page_key in transfer.keys
        }
        pending_load_tokens = getattr(self, "pending_load_tokens", None)
        if pending_load_tokens is None:
            pending_load_tokens = self.pending_load_tokens = {}
        pending_load_tokens[rid] = len(logical_pages) * self.page_size
        pending_load_started = getattr(self, "pending_load_started", None)
        if pending_load_started is None:
            pending_load_started = self.pending_load_started = {}
        pending_load_started[rid] = time.perf_counter()
        return True

    def prepare_load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        """Acquire key-indexed Mooncake sessions for a future range read."""
        if not self.host_prefetch_enabled:
            return False
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not expanded:
            return False
        return self._prepare_expanded_load(rid, expanded)

    def _prepare_expanded_load(self, rid: str, expanded: list[PoolTransfer]) -> bool:
        keys = []
        seen = set()
        for transfer in expanded:
            component_keys, _ = self.storage._get_hybrid_page_component_keys(
                list(transfer.keys), transfer
            )
            for key in self.storage._tag_keys(component_keys):
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        if not keys:
            return False

        # Reserve before dropping the lock: disjoint starts may query in
        # parallel, while a shared key or RID waits for its owner to commit.
        owned_tokens = []
        while True:
            with self.session_lock:
                starting = getattr(self, "session_starting", None)
                if starting is None:
                    starting = self.session_starting = {}
                tokens = [("rid", rid)] + [("key", key) for key in keys]
                blockers = {starting[token] for token in tokens if token in starting}
                if not blockers:
                    if rid in self.prepared_load_sessions:
                        if self.prepared_load_sessions[rid] != keys:
                            return False
                        reused_keys = keys
                    else:
                        acquired, new_keys, reused_keys = [], [], []
                        for key in keys:
                            if key in self.session_refcounts:
                                self.session_refcounts[key] += 1
                                if self.host_prefetch_enabled:
                                    self.session_sources.setdefault(key, "unknown")
                                    self._lease_bases().pop(key, None)
                                acquired.append(key)
                                reused_keys.append(key)
                            else:
                                new_keys.append(key)
                        event = threading.Event()
                        owned_tokens = [("rid", rid)] + [
                            ("key", key) for key in new_keys
                        ]
                        for token in owned_tokens:
                            starting[token] = event
                    break
            for blocker in blockers:
                blocker.wait()

        if owned_tokens:
            lease_base = time.monotonic() if self.host_prefetch_enabled else 0.0
            start_raised = False
            try:
                if new_keys and self.host_prefetch_enabled:
                    results, sources = (
                        self.storage.store.batch_get_session_start_with_sources(
                            new_keys
                        )
                    )
                    results, sources = list(results), list(sources)
                elif new_keys:
                    results = list(self.storage.store.batch_get_session_start(new_keys))
                    sources = []
                else:
                    results, sources = [], []
            except BaseException:
                logger.warning(
                    "Mooncake get session start raised for rid=%s", rid, exc_info=True
                )
                results, sources = [], []
                start_raised = True
            with self.session_lock:
                failed = len(results) != len(new_keys) or any(
                    result != 0 for result in results
                )
                for index, key in enumerate(new_keys):
                    if index < len(results) and results[index] == 0:
                        self.session_refcounts[key] = 1
                        if self.host_prefetch_enabled:
                            source = (
                                sources[index] if index < len(sources) else "unknown"
                            )
                            self.session_sources[key] = str(source).lower()
                            self._lease_bases()[key] = lease_base
                        acquired.append(key)
                try:
                    if failed:
                        # A binding exception can follow a partial native start.
                        self._rollback_session_refs_locked(
                            acquired + new_keys if start_raised else acquired
                        )
                    else:
                        self.prepared_load_sessions[rid] = acquired
                finally:
                    for token in owned_tokens:
                        starting.pop(token, None)
                    event.set()
            if failed:
                return False

        # New keys already queried the master; only reused sessions need checking.
        if reused_keys and not self._refresh_session_keys(reused_keys):
            self._abort_prepared_load_now(rid)
            return False
        return True

    def _refresh_session_keys(self, keys: list[str], *, force: bool = False) -> bool:
        """Apply the admission lease-age check before explicitly refreshing."""
        with self.session_lock:
            bases = [self._lease_bases().get(key) for key in keys]
            private = all(self.session_refcounts.get(key, 0) == 1 for key in keys)
        if not keys:
            return False
        oldest = None if None in bases else min(bases)
        # Include time spent waiting for another request's session-start RPC.
        age = float("inf") if oldest is None else time.monotonic() - oldest
        if (
            not force
            and self._dfs_read_policy_allows_read()
            and self.session_refresh_age_s > 0
            and private
            and age < self.session_refresh_age_s
        ):
            return True
        lease_base = time.monotonic()
        try:
            results = list(self.storage.store.batch_get_session_refresh(keys))
        except BaseException:
            logger.warning("Mooncake session refresh failed", exc_info=True)
            results = []
        ok = len(results) == len(keys) and all(result == 0 for result in results)
        with self.session_lock:
            bases = self._lease_bases()
            for key in keys:
                if not ok:
                    bases.pop(key, None)
                elif key in bases:
                    # Shared or ended keys must not regain a private lease base.
                    bases[key] = lease_base
        return ok

    def submit_host_prefetch(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        if not self.host_prefetch_enabled:
            return False
        kv_transfer = next(
            (transfer for transfer in transfers if transfer.name == PoolName.KV), None
        )
        if kv_transfer is None or not kv_transfer.keys:
            return False
        with self.host_prefetch_lock:
            active = sum(
                entry.get("state")
                in {
                    "queued",
                    "preparing",
                    "reading",
                    "dfs_prefetched",
                    "metadata_ready",
                    "no_prefetch_needed",
                    "claimed",
                    "loading",
                }
                for entry in self.host_prefetch_entries.values()
            )
            if rid in self.host_prefetch_entries or active >= self.host_prefetch_limit:
                return False
            self.host_prefetch_generation += 1
            generation = self.host_prefetch_generation
            queued_transfers = list(transfers)
            self.host_prefetch_entries[rid] = {
                "state": "queued",
                "queued_at": time.monotonic(),
                "cancelled": False,
                "transfers": queued_transfers,
                "session_rid": self._host_prefetch_session_rid(rid, generation),
            }

        # Session creation can contact DFS. The scheduler only publishes the
        # work item; this worker owns both preparation and the DFS read.
        self.host_prefetch_queue.put((rid, queued_transfers))
        self._log_host_prefetch_metric("event", "submitted")
        return True

    def get_host_prefetch_status(self, rid: str) -> str | None:
        if not self.host_prefetch_enabled:
            return None
        with self.host_prefetch_lock:
            entry = self.host_prefetch_entries.get(rid)
            if entry is None:
                return None
            return str(entry.get("state"))

    def revalidate_host_prefetch(self, rid: str) -> bool:
        if not self.host_prefetch_enabled:
            return False
        with self.host_prefetch_lock:
            entry = self.host_prefetch_entries.get(rid)
            if (
                entry is None
                or entry.get("state")
                not in {"dfs_prefetched", "no_prefetch_needed", "metadata_ready"}
                or entry.get("cancelled")
            ):
                return False
            session_rid = str(entry["session_rid"])
            needs_refresh = entry.get("state") != "dfs_prefetched"
        with self.session_lock:
            keys = list(self.prepared_load_sessions.get(session_rid, ()))
        # Without complete prefetched data, admission must validate the current
        # replicas even when the retained session is young.
        return self._refresh_session_keys(keys, force=needs_refresh)

    def revalidate_no_prefetch_needed(self, rid: str) -> bool:
        """Validate the retained memory session before transferring ownership."""
        return self.revalidate_host_prefetch(rid)

    def claim_ready_host_prefetch(self, rid: str) -> bool:
        if not self.host_prefetch_enabled:
            return False
        # Session RPCs may hold session_lock; wait before locking worker state.
        # Keep session ownership and the claimed state atomic under both locks.
        with self.session_lock, self.host_prefetch_lock:
            entry = self.host_prefetch_entries.get(rid)
            if entry is None or entry.get("state") not in {
                "dfs_prefetched",
                "no_prefetch_needed",
                "metadata_ready",
            }:
                return False
            session_rid = str(entry["session_rid"])
            if (
                rid in self.prepared_load_sessions
                or session_rid not in self.prepared_load_sessions
            ):
                return False
            self.prepared_load_sessions[rid] = self.prepared_load_sessions.pop(
                session_rid
            )
            entry["state"] = "claimed"
            ready_at = entry.get("ready_at")
        if ready_at is not None:
            self._log_host_prefetch_metric(
                "claim", "claimed", time.monotonic() - ready_at
            )
        return True

    def cancel_host_prefetch(self, rid: str) -> None:
        if not self.host_prefetch_enabled:
            return
        with self.host_prefetch_lock:
            entry = self.host_prefetch_entries.get(rid)
            if entry is None:
                return
            state = str(entry.get("state"))
            session_rid = str(entry["session_rid"])
            if state in {"preparing", "reading", "loading"}:
                entry["cancelled"] = True
                return
            self.host_prefetch_entries.pop(rid, None)
        if state == "queued":
            self._log_host_prefetch_metric(
                "result", "cancelled", time.monotonic() - entry["queued_at"]
            )
        elif state == "dfs_prefetched":
            self._log_host_prefetch_metric("event", "discarded_ready")
        self._abort_prepared_load_now(rid if state == "claimed" else session_rid)

    @staticmethod
    def _host_prefetch_session_rid(rid: str, generation: int) -> str:
        return f"__sglang_waiting_queue_prefetch__:{rid}:{generation}"

    def host_prefetch_thread_func(self) -> None:
        if envs.SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING.get():
            prefetch_batch = getattr(
                self.storage.store, "batch_get_session_prefetch_batch", None
            )
            if callable(prefetch_batch):
                self._host_prefetch_batch_thread_func(prefetch_batch)
                return
        self._host_prefetch_single_thread_func()

    def _host_prefetch_single_thread_func(self) -> None:
        while True:
            task = self.host_prefetch_queue.get()
            try:
                if task is None:
                    return
                rid, transfers = task
                with self.host_prefetch_lock:
                    entry = self.host_prefetch_entries.get(rid)
                    if entry is None or entry.get("transfers") is not transfers:
                        continue
                    session_rid = str(entry["session_rid"])
                    if entry.get("cancelled"):
                        self.host_prefetch_entries.pop(rid, None)
                        continue
                    entry["state"] = "preparing"

                try:
                    prepared = self.prepare_load(session_rid, transfers)
                except BaseException:
                    logger.warning(
                        "Mooncake waiting-queue session preparation failed for rid=%s",
                        rid,
                        exc_info=True,
                    )
                    prepared = False
                with self.session_lock:
                    keys = list(self.prepared_load_sessions.get(session_rid, ()))
                if not prepared or not keys:
                    self._finish_host_prefetch(rid, entry, session_rid, "failed")
                    continue

                with self.session_lock:
                    sources = {
                        key: self.session_sources.get(key, "unknown") for key in keys
                    }
                dfs_keys = [key for key in keys if sources[key] in {"dfs", "unknown"}]
                if not dfs_keys:
                    self._finish_host_prefetch(
                        rid, entry, session_rid, "no_prefetch_needed", keys=keys
                    )
                    continue

                with self.host_prefetch_lock:
                    current = self.host_prefetch_entries.get(rid)
                    if current is not entry or current.get("cancelled"):
                        cancelled = True
                    else:
                        cancelled = False
                        current["state"] = "reading"
                if cancelled:
                    self._finish_host_prefetch(rid, entry, session_rid, "failed")
                    continue
                try:
                    results = list(
                        self.storage.store.batch_get_session_prefetch(dfs_keys)
                    )
                    outcome = _host_prefetch_outcome(results, len(dfs_keys))
                except BaseException:
                    logger.warning(
                        "Mooncake waiting-queue DFS prefetch failed for rid=%s",
                        rid,
                        exc_info=True,
                    )
                    outcome = "failed"
                self._finish_host_prefetch(
                    rid,
                    entry,
                    session_rid,
                    outcome,
                )
            finally:
                self.host_prefetch_queue.task_done()

    def _host_prefetch_batch_thread_func(self, prefetch_batch) -> None:
        stop = False
        while not stop:
            task = self.host_prefetch_queue.get()
            tasks = [task]
            if callable(prefetch_batch) and task is not None:
                # Take the queued snapshot without waiting for more requests.
                for _ in range(self.host_prefetch_queue.qsize()):
                    try:
                        queued = self.host_prefetch_queue.get_nowait()
                    except Empty:
                        break
                    tasks.append(queued)
                    if queued is None:
                        break
            try:
                reading = []
                for task in tasks:
                    if task is None:
                        stop = True
                        break
                    rid, transfers = task
                    with self.host_prefetch_lock:
                        entry = self.host_prefetch_entries.get(rid)
                        if entry is None or entry.get("transfers") is not transfers:
                            continue
                        session_rid = str(entry["session_rid"])
                        if entry.get("cancelled"):
                            self.host_prefetch_entries.pop(rid, None)
                            continue
                        entry["state"] = "preparing"

                    try:
                        prepared = self.prepare_load(session_rid, transfers)
                    except BaseException:
                        logger.warning(
                            "Mooncake waiting-queue session preparation failed for rid=%s",
                            rid,
                            exc_info=True,
                        )
                        prepared = False
                    with self.session_lock:
                        keys = list(self.prepared_load_sessions.get(session_rid, ()))
                        dfs_keys = [
                            key
                            for key in keys
                            if self.session_sources.get(key, "unknown")
                            in {"dfs", "unknown"}
                        ]
                    if not prepared or not keys:
                        self._finish_host_prefetch(rid, entry, session_rid, "failed")
                        continue
                    if not dfs_keys:
                        self._finish_host_prefetch(
                            rid, entry, session_rid, "no_prefetch_needed", keys=keys
                        )
                        continue
                    with self.host_prefetch_lock:
                        current = self.host_prefetch_entries.get(rid)
                        cancelled = current is not entry or current.get("cancelled")
                    if cancelled:
                        self._finish_host_prefetch(rid, entry, session_rid, "failed")
                        continue
                    reading.append((rid, entry, session_rid, dfs_keys))
                # Preparing a later request may block while an earlier one is
                # cancelled. Check the complete snapshot at the dispatch boundary.
                cancelled_reading = []
                retained = []
                with self.host_prefetch_lock:
                    for item in reading:
                        rid, entry, _, _ = item
                        current = self.host_prefetch_entries.get(rid)
                        if current is not entry or entry.get("cancelled"):
                            cancelled_reading.append(item)
                        else:
                            entry["state"] = "reading"
                            retained.append(item)
                for rid, entry, session_rid, _ in cancelled_reading:
                    self._finish_host_prefetch(rid, entry, session_rid, "failed")
                reading = retained
                if not reading:
                    continue
                try:
                    if callable(prefetch_batch):
                        batch_results = [
                            list(results)
                            for results in prefetch_batch([item[3] for item in reading])
                        ]
                    else:
                        batch_results = [
                            list(
                                self.storage.store.batch_get_session_prefetch(
                                    reading[0][3]
                                )
                            )
                        ]
                except BaseException:
                    logger.warning(
                        "Mooncake waiting-queue DFS prefetch batch failed",
                        exc_info=True,
                    )
                    batch_results = []
                for index, (rid, entry, session_rid, dfs_keys) in enumerate(reading):
                    results = batch_results[index] if index < len(batch_results) else []
                    outcome = (
                        _host_prefetch_outcome(results, len(dfs_keys))
                        if len(batch_results) == len(reading)
                        else "failed"
                    )
                    self._finish_host_prefetch(
                        rid,
                        entry,
                        session_rid,
                        outcome,
                    )
            finally:
                for _ in tasks:
                    self.host_prefetch_queue.task_done()

    def _finish_host_prefetch(
        self,
        rid: str,
        entry: dict[str, object],
        session_rid: str,
        outcome: str,
        *,
        keys: list[str] | None = None,
    ) -> None:
        keep_session = False
        with self.host_prefetch_lock:
            current = self.host_prefetch_entries.get(rid)
            cancelled = bool(
                current is not entry or current is None or current.get("cancelled")
            )
            if (
                current is entry
                and outcome
                in {"dfs_prefetched", "no_prefetch_needed", "metadata_ready"}
                and not cancelled
            ):
                current["state"] = outcome
                if outcome == "dfs_prefetched":
                    current["ready_at"] = time.monotonic()
                # Capacity fallback retains the session and any completed reads;
                # the normal range-read path fetches only the missing objects.
                keep_session = True
            if current is entry:
                if cancelled:
                    self.host_prefetch_entries.pop(rid, None)
                elif outcome not in {
                    "dfs_prefetched",
                    "no_prefetch_needed",
                    "metadata_ready",
                }:
                    current["state"] = "failed"
        if current is entry:
            self._log_host_prefetch_metric(
                "result",
                "cancelled" if cancelled else outcome,
                time.monotonic() - entry["queued_at"],
            )
        if not keep_session:
            self._abort_prepared_load_now(session_rid)

    def _log_host_prefetch_metric(
        self, kind: str, event: str, duration: float = 0.0
    ) -> None:
        collector = getattr(self, "storage_metrics_collector", None)
        if collector is None:
            return
        try:
            if kind == "result":
                collector.log_waiting_queue_prefetch_result(event, duration)
            elif kind == "claim":
                collector.log_waiting_queue_prefetch_claim(duration)
            else:
                collector.log_waiting_queue_prefetch_event(event)
        except Exception:
            logger.warning(
                "Failed to record waiting-queue prefetch metrics.", exc_info=True
            )

    def _rollback_session_refs_locked(self, keys: list[str]) -> bool:
        to_end = []
        for key in keys:
            count = self.session_refcounts.get(key, 0)
            if count <= 1:
                self.session_refcounts.pop(key, None)
                if self.host_prefetch_enabled:
                    self.session_sources.pop(key, None)
                    self._lease_bases().pop(key, None)
                to_end.append(key)
            else:
                self.session_refcounts[key] = count - 1
        if to_end:
            try:
                result = self.storage.store.batch_get_session_end(to_end)
                if result not in (0, None):
                    raise RuntimeError(f"Mooncake session end failed: {result}")
            except BaseException:
                logger.warning(
                    "Mooncake get session cleanup failed for %d keys.",
                    len(to_end),
                    exc_info=True,
                )
                return False
        return True

    def _abort_prepared_load_now(self, rid: str) -> bool:
        with self.session_lock:
            keys = self.prepared_load_sessions.pop(rid, [])
            return self._rollback_session_refs_locked(keys)

    def abort_prepared_load(self, rid: str) -> bool:
        if not self.host_prefetch_enabled:
            return True
        with self.host_prefetch_lock:
            entry = self.host_prefetch_entries.get(rid)
            if entry is not None and entry.get("state") in {"claimed", "loading"}:
                self.host_prefetch_entries.pop(rid, None)
        return self._abort_prepared_load_now(rid)

    def cancel_queued_load(self, rid: str) -> bool:
        cancelled = self.pending_loads.pop(rid, None) is not None
        if not cancelled:
            # A dispatched load still needs its token/time record at completion.
            return False
        getattr(self, "pending_load_tokens", {}).pop(rid, None)
        getattr(self, "pending_load_started", {}).pop(rid, None)
        if self.host_prefetch_enabled:
            self.abort_prepared_load(rid)
        return True

    def num_completed_loads(self) -> int:
        return self.completed_loads.qsize()

    def wait_for_pending_loads(self) -> None:
        self.load_queue.join()

    def pop_completed_load(self) -> tuple[list[str], bool]:
        return self.completed_loads.get_nowait()

    def freeze_gc_once(self) -> None:
        if self.gc_frozen:
            return
        # Transfer metadata creates many short-lived lists. Keep the mature
        # model graph out of cyclic GC scans before load or offload traffic.
        freeze_gc("Mooncake direct linker")
        self.gc_frozen = True

    def start_layer_wise_loading(self) -> int:
        if not self.pending_loads:
            return -1
        self.freeze_gc_once()
        pending = self.pending_loads
        self.pending_loads = {}

        counter_index = self.layer_done_counter.update_producer()
        ready_event = device_module.Event()
        ready_event.record()
        self.load_queue.put((counter_index, pending, ready_event))
        self.stats["load"] += len(pending)
        return counter_index

    def load_thread_func(self) -> None:
        while True:
            task = self.load_queue.get()
            try:
                if task is None:
                    return
                counter_index, pending, ready_event = task
                success = False
                try:
                    ready_event.synchronize()
                    if self.host_prefetch_enabled:
                        success = self.load_layer_wise(
                            counter_index,
                            list(pending.values()),
                            request_ids=list(pending),
                        )
                    else:
                        success = self.load_layer_wise(
                            counter_index, list(pending.values())
                        )
                except BaseException as error:
                    self.layer_done_counter.fail(counter_index, error)
                    logger.exception("Mooncake layer-wise load batch failed")
                    if self.host_prefetch_enabled:
                        for rid in pending:
                            try:
                                self.abort_prepared_load(rid)
                            except BaseException:
                                logger.exception(
                                    "Mooncake undispatched session cleanup failed"
                                )
                finally:
                    self._finish_prefetch_metrics(list(pending), success is True)
                    self.completed_loads.put((list(pending), success))
            finally:
                self.load_queue.task_done()

    def load_layer_wise(
        self,
        counter_index: int,
        request_transfers: list[list[PoolTransfer]],
        *,
        request_ids: list[str] | None = None,
    ) -> bool:
        started = []
        success = False
        page_wise = False
        maybe_fail = arm_load_failure_injection(self.tp_rank)
        try:
            if self.host_prefetch_enabled:
                if request_ids is None:
                    raise ValueError("Prefetched loads require request IDs")
                for rid in request_ids:
                    with self.session_lock:
                        prepared = rid in self.prepared_load_sessions
                    if not prepared:
                        raise RuntimeError(
                            f"Load admitted without prepared session: rid={rid}"
                        )
            batches: dict[PoolName, tuple[list[str], list[int]]] = {}
            for transfers in request_transfers:
                for transfer in transfers:
                    keys, locations = batches.setdefault(transfer.name, ([], []))
                    component_keys, _ = self.storage._get_hybrid_page_component_keys(
                        list(transfer.keys), transfer
                    )
                    keys.extend(self.storage._tag_keys(component_keys))
                    locations.extend(
                        self.pools[transfer.name].prepare_locations(
                            transfer.host_indices
                        )
                    )
            # Session identity is key-based; read entries retain every destination.
            session_keys = list(
                dict.fromkeys(key for keys, _ in batches.values() for key in keys)
            )
            self._reselect_load_sessions_if_needed(session_keys)
            if not self.host_prefetch_enabled and session_keys:
                keys_to_start = session_keys
                acquired = []
                started.append(acquired)
                for attempt in range(2):
                    try:
                        result = list(
                            self.storage.store.batch_get_session_start(keys_to_start)
                        )
                    except BaseException:
                        # A binding/backend exception may follow a partial start.
                        acquired.extend(keys_to_start)
                        raise
                    acquired.extend(
                        key for key, code in zip(keys_to_start, result) if code == 0
                    )
                    failed = [
                        key
                        for i, key in enumerate(keys_to_start)
                        if i >= len(result) or result[i] != 0
                    ]
                    if not failed or len(result) > len(keys_to_start):
                        break
                    if attempt == 0:
                        logger.warning(
                            "Mooncake get session start partial failure "
                            "(keys=%d, failed=%d), retrying failed keys once: results=%s",
                            len(keys_to_start),
                            len(failed),
                            result,
                        )
                        keys_to_start = failed
                if failed or len(result) != len(keys_to_start):
                    failed_get_cache = getattr(self.storage, "failed_get_cache", None)
                    if failed_get_cache is not None:
                        failed_get_cache.update_batch([], failed)
                    raise RuntimeError(
                        f"Mooncake get session start failed: keys={len(session_keys)}, "
                        f"failed={len(failed)}, results={result}"
                    )
            # Complete DFS prefetch buffers can use the existing per-layer reads.
            # Older wheels retain the MEMORY-only source check.
            layerwise_ready = getattr(
                self.storage.store, "all_get_sessions_layerwise_ready", None
            )
            if not callable(layerwise_ready):
                layerwise_ready = getattr(
                    self.storage.store, "all_get_sessions_memory", None
                )
            page_wise = self.enable_page_wise_load
            if page_wise and callable(layerwise_ready):
                try:
                    page_wise = not layerwise_ready(session_keys)
                except Exception:
                    logger.warning(
                        "Mooncake session source inspection failed; treating sources as unknown",
                        exc_info=True,
                    )
            read_layout = getattr(self, "read_layout_enabled", False)
            if page_wise:
                if read_layout:
                    self._load_page_wise_with_read_layout(batches, maybe_fail)
                else:
                    self._load_page_wise_ranges(counter_index, batches, maybe_fail)
                for layer in range(self.num_layers):
                    self.layer_done_counter.complete(counter_index, layer)
            else:
                if read_layout:
                    self._load_with_read_layout(counter_index, batches, maybe_fail)
                else:
                    self._load_layer_wise_ranges(counter_index, batches, maybe_fail)
            success = True
        except BaseException as error:
            self.layer_done_counter.fail(counter_index, error)
            logger.exception("Mooncake layer-wise load batch failed")
        finally:
            if self.host_prefetch_enabled:
                for rid in request_ids or ():
                    try:
                        if self.abort_prepared_load(rid) is False:
                            raise RuntimeError(
                                f"Mooncake session cleanup failed: rid={rid}"
                            )
                    except BaseException as error:
                        self.layer_done_counter.fail(counter_index, error)
                        logger.exception("Mooncake load session cleanup failed")
                        success = False
            else:
                for keys in started:
                    if not keys:
                        continue
                    try:
                        result = self.storage.store.batch_get_session_end(keys)
                        if result not in (0, None):
                            raise RuntimeError(f"Mooncake session end failed: {result}")
                    except BaseException as error:
                        self.layer_done_counter.fail(counter_index, error)
                        logger.exception("Mooncake load session cleanup failed")
                        success = False
        return success

    def _load_layer_wise_ranges(self, counter_index: int, batches, maybe_fail) -> None:
        for layer in range(self.num_layers):
            for name, (keys, locations) in batches.items():
                meta = self.pools[name].get_prepared_layer_range_meta(locations, layer)
                if meta is None:
                    continue
                ptrs, sizes, offsets = meta
                maybe_fail(name, f"layer={layer}")
                result = self.storage.store.batch_get_into_multi_buffer_ranges(
                    keys,
                    ptrs,
                    sizes,
                    offsets,
                )
                expected = [sum(item) for item in sizes]
                if (
                    result is None
                    or isinstance(result, int)
                    or list(result) != expected
                ):
                    self._report_dfs_read_results(result)
                    raise RuntimeError(
                        f"Mooncake range get failed for pool={name}, "
                        f"layer={layer}: transferred={result}, "
                        f"expected={expected}"
                    )
            self.layer_done_counter.complete(counter_index, layer)

    def _load_with_read_layout(self, counter_index: int, batches, maybe_fail) -> None:
        from mooncake.store import ReadComponent, ReadKeyMapping, ReadLayout

        if getattr(self, "prepared_read_layout_enabled", False):
            self._load_with_prepared_read_layout(counter_index, batches, maybe_fail)
            return

        for layer in range(self.num_layers):
            layouts = []
            expected = []
            for name, (keys, locations) in batches.items():
                pool = self.pools[name]
                items = pool.get_layer_range_components(layer)
                if not items:
                    continue
                maybe_fail(name, f"layer={layer}")
                layouts.append(
                    ReadLayout(
                        keys=keys,
                        rows=locations,
                        key_mapping=(
                            ReadKeyMapping.PER_ROW
                            if pool.packed
                            else ReadKeyMapping.PER_ROW_COMPONENT
                        ),
                        components=[
                            ReadComponent(
                                destination_base=base,
                                destination_stride=stride,
                                byte_count=size,
                                source_offset=offset,
                            )
                            for base, stride, size, offset in items
                        ],
                    )
                )
                expected.append(
                    [sum(item[2] for item in items)] * len(keys)
                    if pool.packed
                    else [item[2] for _ in locations for item in items]
                )
            if layouts:
                result = self.storage.store.batch_get_into_layouts(layouts)
                if result is None or list(map(list, result)) != expected:
                    if result is not None:
                        self._report_dfs_read_results(
                            code for codes in result for code in codes
                        )
                    raise RuntimeError(
                        f"Mooncake layout get failed for layer={layer}: "
                        f"transferred={result}, expected={expected}"
                    )
            self.layer_done_counter.complete(counter_index, layer)

    def _load_with_prepared_read_layout(
        self, counter_index: int, batches, maybe_fail
    ) -> None:
        from mooncake.store import ReadComponent, ReadKeyMapping, ReadLayout

        pools = [(name, self.pools[name]) for name in batches]
        # Copy keys/rows into native storage once. Only the small component
        # vectors cross the binding for subsequent layers.
        layouts = [
            ReadLayout(
                keys=keys,
                rows=locations,
                key_mapping=(
                    ReadKeyMapping.PER_ROW
                    if pool.packed
                    else ReadKeyMapping.PER_ROW_COMPONENT
                ),
                components=[],
            )
            for (_, pool), (keys, locations) in zip(pools, batches.values())
        ]
        reader = self.storage.store.prepare_read_layouts(layouts)
        for layer in range(self.num_layers):
            components = []
            for name, pool in pools:
                items = pool.get_layer_range_components(layer) or ()
                if items:
                    maybe_fail(name, f"layer={layer}")
                components.append(
                    [
                        ReadComponent(
                            destination_base=base,
                            destination_stride=stride,
                            byte_count=size,
                            source_offset=offset,
                        )
                        for base, stride, size, offset in items
                    ]
                )
            failures = reader.read(components)
            if failures is None or failures:
                if failures is not None:
                    self._report_dfs_read_results(failures)
                raise RuntimeError(
                    f"Mooncake prepared layout get failed for layer={layer}: "
                    f"results={failures}"
                )
            self.layer_done_counter.complete(counter_index, layer)

    def _finish_prefetch_metrics(self, rids: list[str], success: bool) -> None:
        pending_load_tokens = getattr(self, "pending_load_tokens", {})
        pending_load_started = getattr(self, "pending_load_started", {})
        completed_at = time.perf_counter()
        tokens = 0
        for rid in rids:
            request_tokens = pending_load_tokens.pop(rid, 0)
            started = pending_load_started.pop(rid, completed_at)
            if request_tokens <= 0:
                continue
            self._log_l4_prefetch_metric(
                request_tokens, completed_at - started, success
            )
            tokens += request_tokens
        if not success or tokens <= 0:
            return
        recorder = getattr(
            getattr(self.storage, "store", None), "record_prefetched_tokens", None
        )
        if recorder is not None:
            try:
                recorder(tokens)
            except BaseException:
                logger.warning(
                    "Failed to record Mooncake prefetched token metric.",
                    exc_info=True,
                )

    def _log_l4_prefetch_metric(
        self, tokens: int, duration: float, success: bool
    ) -> None:
        collector = getattr(self, "storage_metrics_collector", None)
        if collector is None or tokens <= 0:
            return
        try:
            collector.log_l4_prefetch("mooncake", tokens, duration, success)
        except BaseException:
            logger.warning(
                "Failed to record SGLang direct-storage prefetch metrics.",
                exc_info=True,
            )

    def _load_page_wise_with_read_layout(self, batches, maybe_fail) -> None:
        from mooncake.store import ReadComponent, ReadKeyMapping, ReadLayout

        layouts = []
        expected = []
        for name, (keys, locations) in batches.items():
            pool = self.pools[name]
            # Non-packed keys are row-major, one object per physical component.
            object_count = 1 if pool.packed else len(pool.buffer_meta)
            if len(keys) != len(locations) * object_count:
                raise ValueError(f"Mooncake pool={name} page-wise key/row mismatch")
            object_items = [[] for _ in range(object_count)]
            for layer in range(self.num_layers):
                items = pool.get_layer_range_components(layer)
                if not items:
                    continue
                if len(items) % object_count:
                    raise ValueError(f"Mooncake pool={name} component count mismatch")
                width = len(items) // object_count
                for index in range(object_count):
                    object_items[index].extend(
                        items[index * width : (index + 1) * width]
                    )
            for index, items in enumerate(object_items):
                if not items:
                    continue
                object_keys = keys[index::object_count]
                layouts.append(
                    ReadLayout(
                        keys=object_keys,
                        rows=locations,
                        key_mapping=ReadKeyMapping.PER_ROW,
                        components=[
                            ReadComponent(
                                destination_base=base,
                                destination_stride=stride,
                                byte_count=size,
                                source_offset=offset,
                            )
                            for base, stride, size, offset in items
                        ],
                    )
                )
                expected.append([sum(item[2] for item in items)] * len(object_keys))
        maybe_fail("aggregated", "complete_page")
        if layouts:
            result = self.storage.store.batch_get_into_layouts(layouts)
            if result is None or list(map(list, result)) != expected:
                if result is not None:
                    self._report_dfs_read_results(
                        code for codes in result for code in codes
                    )
                raise RuntimeError(
                    "Mooncake page-wise layout get failed: "
                    f"transferred={result}, expected={expected}"
                )

    def _load_page_wise_ranges(self, counter_index: int, batches, maybe_fail) -> None:
        """Load all layer ranges for each page before exposing the data."""
        all_keys: list[str] = []
        all_ptrs: list[list[int]] = []
        all_sizes: list[list[int]] = []
        all_offsets: list[list[int]] = []
        for name, (keys, locations) in batches.items():
            ptrs: list[list[int]] = [[] for _ in keys]
            sizes: list[list[int]] = [[] for _ in keys]
            offsets: list[list[int]] = [[] for _ in keys]

            for layer in range(self.num_layers):
                meta = self.pools[name].get_prepared_layer_range_meta(locations, layer)
                if meta is None:
                    continue
                layer_ptrs, layer_sizes, layer_offsets = meta
                if not (
                    len(layer_ptrs)
                    == len(layer_sizes)
                    == len(layer_offsets)
                    == len(keys)
                ):
                    raise ValueError(
                        f"Mooncake pool={name} layer={layer} produced "
                        f"{len(layer_ptrs)} range entries for {len(keys)} keys."
                    )
                for index in range(len(keys)):
                    ptrs[index].extend(layer_ptrs[index])
                    sizes[index].extend(layer_sizes[index])
                    offsets[index].extend(layer_offsets[index])

            all_keys.extend(keys)
            all_ptrs.extend(ptrs)
            all_sizes.extend(sizes)
            all_offsets.extend(offsets)

        lengths = {
            "keys": len(all_keys),
            "ptrs": len(all_ptrs),
            "sizes": len(all_sizes),
            "offsets": len(all_offsets),
        }
        if len(set(lengths.values())) != 1:
            raise ValueError(
                f"Mooncake page-wise aggregated metadata mismatch: {lengths}."
            )

        # Mooncake's range API is key-major and does not take a pool argument,
        # so differently suffixed physical-pool objects can share one call.
        maybe_fail("aggregated", "complete_page")
        result = self.storage.store.batch_get_into_multi_buffer_ranges(
            all_keys, all_ptrs, all_sizes, all_offsets
        )
        expected = [sum(item) for item in all_sizes]
        if result is None or isinstance(result, int) or list(result) != expected:
            self._report_dfs_read_results(result)
            pool_counts = {str(name): len(keys) for name, (keys, _) in batches.items()}
            raise RuntimeError(
                "Mooncake aggregated range get failed for "
                f"pools={pool_counts}, complete_page: transferred={result}, "
                f"expected={expected}"
            )

    def offload(self, transfers: list[PoolTransfer]) -> bool:
        expanded = self.pool_group.resolve_transfers(transfers, allow_partial=True)
        if not expanded:
            return False
        self.freeze_gc_once()
        if not self.offload_owner:
            self.offload_results.put(True)
            return True
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        tokens = len(kv.keys) * self.page_size
        ready_event = device_module.Event()
        ready_event.record()
        self.offload_queue.put((expanded, tokens, time.perf_counter(), ready_event))
        return True

    def offload_thread_func(self) -> None:
        while True:
            task = self.offload_queue.get()
            metric_recorded = False
            try:
                if task is None:
                    return
                expanded, tokens, started, ready_event = task
                ready_event.synchronize()
                results = self.storage.batch_set_v2(expanded)
                success = all(all(pool_results) for pool_results in results.values())
                self._log_l4_backup_metric(
                    tokens, time.perf_counter() - started, success
                )
                metric_recorded = True
                if success:
                    self.stats["offload"] += 1
                    if self.stats["offload"] == 1:
                        logger.info("Mooncake direct linker offload: tokens=%d", tokens)
                self.offload_results.put(success)
            except BaseException:
                logger.exception("Mooncake offload failed")
                if task is not None and not metric_recorded:
                    _, tokens, started, _ = task
                    self._log_l4_backup_metric(
                        tokens, time.perf_counter() - started, False
                    )
                self.offload_results.put(False)
            finally:
                self.offload_queue.task_done()

    def _log_l4_backup_metric(
        self, tokens: int, duration: float, success: bool
    ) -> None:
        collector = getattr(self, "storage_metrics_collector", None)
        if collector is None:
            return
        try:
            # This branch intentionally does not guess DFS versus local disk.
            # Its Mooncake configuration owns that routing decision.
            collector.log_l4_backup("mooncake", tokens, duration, success)
        except BaseException:
            logger.warning(
                "Failed to record SGLang L4 backup metrics.",
                exc_info=True,
            )

    def num_completed_offloads(self) -> int:
        return self.offload_results.qsize()

    def pop_completed_offload(self) -> bool:
        return self.offload_results.get_nowait()

    def reset(self) -> None:
        if self.host_prefetch_threads:
            with self.host_prefetch_lock:
                for entry in self.host_prefetch_entries.values():
                    entry["cancelled"] = True
            self.host_prefetch_queue.join()
            for rid in list(self.pending_loads):
                self.abort_prepared_load(rid)
        self.pending_loads.clear()
        getattr(self, "pending_load_tokens", {}).clear()
        getattr(self, "pending_load_started", {}).clear()
        self.load_queue.join()
        self.offload_queue.join()
        if self.host_prefetch_threads:
            for rid in list(self.prepared_load_sessions):
                self.abort_prepared_load(rid)
            with self.host_prefetch_lock:
                self.host_prefetch_entries.clear()
        while True:
            try:
                self.offload_results.get_nowait()
            except Empty:
                break
        while True:
            try:
                self.completed_loads.get_nowait()
            except Empty:
                break
        self.layer_done_counter.reset()

    def close(self) -> None:
        self.reset()
        self.load_queue.put(None)
        self.offload_queue.put(None)
        for _ in self.host_prefetch_threads:
            self.host_prefetch_queue.put(None)
        self.load_thread.join()
        self.offload_thread.join()
        for thread in self.host_prefetch_threads:
            thread.join()
        logger.info("Mooncake direct linker stats: %s", self.stats)
        self.storage.close()
