"""Queued prefetches share a native submission, retaining request lifetimes."""

import ctypes
import threading
import types
import unittest
from contextlib import ExitStack
from queue import Queue

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer  # noqa: E402
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (  # noqa: E402
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (  # noqa: E402
    UnifiedCacheLinkerWrapper,
)

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class NativeStore:
    def __init__(self):
        self.submissions = []
        self.ended = []
        self.reading = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.failed_key = None
        self.raise_read = False
        self.codes = {}
        self.sessions = set()
        self.buffers = {}
        self.starts = []
        self.refreshed = []
        self.refresh_code = 0
        self.demand_reads = []

    def batch_get_session_start_with_sources(self, keys):
        self.starts.append(list(keys))
        self.sessions.update(keys)
        return [0] * len(keys), ["dfs"] * len(keys)

    def prefetch_results(self, keys):
        results = [
            self.codes.get(key, -1 if key == self.failed_key else 0) for key in keys
        ]
        for key, code in zip(keys, results):
            if code == 0:
                self.buffers[key] = key.encode()[:4].ljust(4, b"_")
        return results

    def batch_get_session_prefetch(self, keys):
        self.submissions.append([list(keys)])
        return self.prefetch_results(keys)

    def batch_get_session_prefetch_batch(self, requests):
        self.submissions.append([list(keys) for keys in requests])
        self.reading.set()
        assert self.release.wait(timeout=5)
        if self.raise_read:
            raise RuntimeError("injected read failure")
        return [self.prefetch_results(keys) for keys in requests]

    def batch_get_session_end(self, keys):
        self.ended.extend(keys)
        self.sessions.difference_update(keys)
        for key in keys:
            self.buffers.pop(key, None)

    def batch_get_session_refresh(self, keys):
        self.refreshed.append(list(keys))
        return [self.refresh_code] * len(keys)

    def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
        transferred = []
        for key, targets, lengths, starts in zip(keys, ptrs, sizes, offsets):
            assert key in self.sessions
            data = self.buffers.get(key)
            if data is None:
                self.demand_reads.append(key)
                data = key.encode()[:4].ljust(4, b"_")
            for target, length, start in zip(targets, lengths, starts):
                ctypes.memmove(target, data[start : start + length], length)
            transferred.append(sum(lengths))
        return transferred


def make_linker(native):
    linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
    linker.host_prefetch_enabled = True
    linker.host_prefetch_limit = 32
    linker.host_prefetch_lock = threading.Lock()
    linker.host_prefetch_entries = {}
    linker.host_prefetch_queue = Queue()
    linker.host_prefetch_generation = 0
    linker.session_lock = threading.Lock()
    linker.prepared_load_sessions = {}
    linker.session_refcounts = {}
    linker.session_sources = {}
    linker.session_lease_base = {}
    linker.session_refresh_age_s = 5
    linker._dfs_read_policy_allows_read = lambda: True
    linker.pool_group = types.SimpleNamespace(
        resolve_transfers=lambda transfers, **_: list(transfers)
    )
    linker.storage = types.SimpleNamespace(
        store=native,
        _get_hybrid_page_component_keys=lambda keys, transfer: (keys, 1),
        _tag_keys=lambda keys: list(keys),
    )
    return linker


class TestMooncakeQueuedPrefetchBatch(CustomTestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            envs.SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING.override(True)
        )
        self.native = NativeStore()
        self.linker = make_linker(self.native)
        self.worker = None

    def tearDown(self):
        self.native.release.set()
        if self.worker is not None:
            if self.worker.is_alive():
                self.linker.host_prefetch_queue.put(None)
            self.worker.join(timeout=10)
            self.assertFalse(self.worker.is_alive())
        for rid in list(self.linker.host_prefetch_entries):
            self.linker.cancel_host_prefetch(rid)
        self.assertFalse(self.linker.prepared_load_sessions)
        self.assertFalse(self.linker.session_refcounts)

    def submit(self, rid, keys):
        self.assertTrue(
            self.linker.submit_host_prefetch(
                rid, [PoolTransfer(name=PoolName.KV, keys=list(keys))]
            )
        )

    def start_and_finish(self):
        self.linker.host_prefetch_queue.put(None)
        self.worker = threading.Thread(
            target=self.linker.host_prefetch_thread_func, daemon=True
        )
        self.worker.start()
        self.worker.join(timeout=10)
        self.assertFalse(self.worker.is_alive())
        self.assertEqual(self.linker.host_prefetch_queue.unfinished_tasks, 0)

    def test_one_worker_reads_all_queued_requests_and_releases_separately(self):
        for index in range(5):
            self.submit(str(index), [f"key-{index}"])
        self.start_and_finish()
        self.assertEqual(
            self.native.submissions, [[[f"key-{index}"] for index in range(5)]]
        )
        self.assertTrue(
            all(
                entry["state"] == "dfs_prefetched"
                for entry in self.linker.host_prefetch_entries.values()
            )
        )
        self.linker.cancel_host_prefetch("1")
        self.assertEqual(self.native.ended, ["key-1"])
        self.assertEqual(len(self.linker.prepared_load_sessions), 4)
        self.assertEqual(self.linker.get_host_prefetch_status("2"), "dfs_prefetched")

    def test_failed_request_does_not_fail_its_peer(self):
        self.native.failed_key = "bad"
        self.submit("a", ["good"])
        self.submit("b", ["bad"])
        self.start_and_finish()
        self.assertEqual(self.linker.get_host_prefetch_status("a"), "dfs_prefetched")
        self.assertEqual(self.linker.get_host_prefetch_status("b"), "failed")
        self.assertEqual(self.native.ended, ["bad"])
        self.assertEqual(self.linker.session_refcounts, {"good": 1})

    def test_capacity_fallback_loads_without_restarting_or_rereading_cached_keys(self):
        """A failed arena must not discard the valid session or completed reads."""
        for batching in (False, True):
            for page_wise in (False, True):
                with self.subTest(batching=batching, page_wise=page_wise):
                    self.native = NativeStore()
                    self.native.codes["miss"] = -200
                    self.linker = make_linker(self.native)
                    with envs.SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING.override(
                        batching
                    ):
                        self.submit("r", ["good", "miss"])
                        self.start_and_finish()
                    self.assertEqual(
                        self.linker.get_host_prefetch_status("r"), "metadata_ready"
                    )
                    self.assertEqual(self.native.ended, [])
                    self.assertTrue(self.linker.revalidate_host_prefetch("r"))
                    # A fresh private session still needs a native admission check.
                    self.assertEqual(self.native.refreshed, [["good", "miss"]])
                    self.assertTrue(self.linker.claim_ready_host_prefetch("r"))
                    outputs = [ctypes.create_string_buffer(4) for _ in range(2)]
                    self.linker.tp_rank = 0
                    self.linker.num_layers = 1
                    self.linker.enable_page_wise_load = page_wise
                    self.linker.page_wise_load_threshold = 1
                    completed, errors = [], []
                    self.linker.layer_done_counter = types.SimpleNamespace(
                        complete=lambda index, layer: completed.append(layer),
                        fail=lambda index, error: errors.append(error),
                    )
                    self.linker.pools = {
                        PoolName.KV: types.SimpleNamespace(
                            prepare_locations=lambda indices: indices,
                            get_prepared_layer_range_meta=lambda locations, layer: (
                                [[ctypes.addressof(outputs[i])] for i in locations],
                                [[4] for _ in locations],
                                [[0] for _ in locations],
                            ),
                        )
                    }
                    transfer = PoolTransfer(
                        name=PoolName.KV, keys=["good", "miss"], host_indices=[0, 1]
                    )
                    self.assertTrue(
                        self.linker.load_layer_wise(0, [[transfer]], request_ids=["r"])
                    )
                    self.assertEqual(
                        [output.raw for output in outputs], [b"good", b"miss"]
                    )
                    self.assertEqual(self.native.starts, [["good", "miss"]])
                    self.assertEqual(self.native.demand_reads, ["miss"])
                    self.assertEqual(completed, [0])
                    self.assertEqual(errors, [])
                    self.assertFalse(self.native.sessions)
                    self.assertFalse(self.native.buffers)
                    self.assertFalse(self.linker.prepared_load_sessions)
                    self.assertFalse(self.linker.session_refcounts)

    def test_capacity_only_failure_is_retained_but_other_errors_are_not(self):
        for code in (-200, -1608, -1607, -70705, -1):
            with self.subTest(code=code):
                self.native = NativeStore()
                self.native.codes["bad"] = code
                self.linker = make_linker(self.native)
                self.submit("r", ["bad"])
                self.start_and_finish()
                retained = code == -200
                self.assertEqual(
                    self.linker.get_host_prefetch_status("r"),
                    "metadata_ready" if retained else "failed",
                )
                self.assertEqual(self.native.sessions, {"bad"} if retained else set())
                self.linker.cancel_host_prefetch("r")
                self.assertEqual(self.native.ended, ["bad"])

    def test_mixed_capacity_and_read_error_does_not_retain_session(self):
        self.native.codes = {"full": -200, "bad": -1607}
        self.submit("r", ["good", "full", "bad"])
        self.start_and_finish()
        self.assertEqual(self.linker.get_host_prefetch_status("r"), "failed")
        self.assertFalse(self.native.sessions)
        self.assertFalse(self.native.buffers)

    def test_capacity_fallback_counts_against_limit_and_shared_keys_release_once(self):
        self.linker.host_prefetch_limit = 2
        self.native.codes["full"] = -200
        self.submit("a", ["shared", "full"])
        self.submit("b", ["shared", "full"])
        self.start_and_finish()
        self.assertEqual(self.linker.get_host_prefetch_status("a"), "metadata_ready")
        self.assertEqual(self.linker.get_host_prefetch_status("b"), "metadata_ready")
        wrapper = UnifiedCacheLinkerWrapper.__new__(UnifiedCacheLinkerWrapper)
        wrapper._waiting_queue_prefetch_enabled = True
        wrapper.pending_host_prefetch_submissions = {}
        wrapper.host_prefetch_hits = {"a": object(), "b": object()}
        wrapper.cache_linker = self.linker
        self.assertEqual(
            wrapper.get_host_prefetch_admission_state("a"), "metadata_ready"
        )
        self.assertFalse(
            self.linker.submit_host_prefetch(
                "c", [PoolTransfer(name=PoolName.KV, keys=["c"])]
            )
        )
        self.linker.cancel_host_prefetch("a")
        self.assertEqual(self.native.ended, [])
        self.assertEqual(self.native.sessions, {"shared", "full"})
        self.assertTrue(self.linker.claim_ready_host_prefetch("b"))
        self.linker.abort_prepared_load("b")
        self.linker.cancel_host_prefetch("b")
        self.assertCountEqual(self.native.ended, ["shared", "full"])
        self.assertFalse(self.native.sessions)
        self.assertFalse(self.native.buffers)

    def test_capacity_session_refresh_failure_rejects_and_can_be_cleaned(self):
        self.native.codes["full"] = -200
        self.submit("r", ["full"])
        self.start_and_finish()
        self.native.refresh_code = -1
        self.assertFalse(self.linker.revalidate_host_prefetch("r"))
        self.assertEqual(self.native.refreshed, [["full"]])
        self.linker.cancel_host_prefetch("r")
        self.assertFalse(self.native.sessions)

    def test_malformed_batch_response_is_not_a_capacity_fallback(self):
        for response in ([[-200]], [[-200, -200], [0]], [[-200], [-200], [0]]):
            with self.subTest(response=response):
                self.native = NativeStore()
                self.native.batch_get_session_prefetch_batch = lambda requests: response
                self.linker = make_linker(self.native)
                self.submit("a", ["a"])
                self.submit("b", ["b"])
                self.start_and_finish()
                self.assertEqual(self.linker.get_host_prefetch_status("a"), "failed")
                self.assertFalse(self.native.sessions & {"a"})
                self.linker.cancel_host_prefetch("a")
                self.linker.cancel_host_prefetch("b")

    def test_capacity_cancel_during_read_waits_for_native_completion(self):
        self.native.codes["full"] = -200
        self.native.release.clear()
        self.submit("r", ["full"])
        self.worker = threading.Thread(
            target=self.linker.host_prefetch_thread_func, daemon=True
        )
        self.worker.start()
        self.assertTrue(self.native.reading.wait(timeout=5))
        self.linker.cancel_host_prefetch("r")
        self.assertEqual(self.native.sessions, {"full"})
        self.assertEqual(self.native.ended, [])
        self.linker.host_prefetch_queue.put(None)
        self.native.release.set()
        self.worker.join(timeout=10)
        self.assertFalse(self.worker.is_alive())
        self.assertIsNone(self.linker.get_host_prefetch_status("r"))
        self.assertEqual(self.native.ended, ["full"])

    def test_cancel_during_read_keeps_session_until_batch_returns(self):
        self.native.release.clear()
        self.submit("a", ["a"])
        self.submit("b", ["b"])
        self.worker = threading.Thread(
            target=self.linker.host_prefetch_thread_func, daemon=True
        )
        self.worker.start()
        self.assertTrue(self.native.reading.wait(timeout=5))
        self.linker.cancel_host_prefetch("a")
        self.assertEqual(self.native.ended, [])
        self.assertEqual(self.linker.session_refcounts, {"a": 1, "b": 1})
        self.linker.host_prefetch_queue.put(None)
        self.native.release.set()
        self.worker.join(timeout=10)
        self.assertFalse(self.worker.is_alive())
        self.assertIsNone(self.linker.get_host_prefetch_status("a"))
        self.assertEqual(self.native.ended, ["a"])
        self.assertEqual(self.linker.get_host_prefetch_status("b"), "dfs_prefetched")

    def test_cancel_while_later_request_prepares_is_not_submitted(self):
        preparing = threading.Event()
        release_prepare = threading.Event()
        original_start = self.native.batch_get_session_start_with_sources

        def start(keys):
            if "b" in keys:
                preparing.set()
                assert release_prepare.wait(timeout=5)
            return original_start(keys)

        self.native.batch_get_session_start_with_sources = start
        self.submit("a", ["shared", "a"])
        self.submit("b", ["shared", "b"])
        self.linker.host_prefetch_queue.put(None)
        self.worker = threading.Thread(
            target=self.linker.host_prefetch_thread_func, daemon=True
        )
        self.worker.start()
        try:
            self.assertTrue(preparing.wait(timeout=5))
            self.assertEqual(self.native.submissions, [])
            self.linker.cancel_host_prefetch("a")
        finally:
            release_prepare.set()
        self.worker.join(timeout=10)
        self.assertFalse(self.worker.is_alive())
        self.assertEqual(self.native.submissions, [[["shared", "b"]]])
        self.assertEqual(self.native.ended, ["a"])
        self.assertEqual(self.linker.session_refcounts, {"shared": 1, "b": 1})
        self.assertIsNone(self.linker.get_host_prefetch_status("a"))
        self.assertEqual(self.linker.get_host_prefetch_status("b"), "dfs_prefetched")
        self.assertEqual(self.linker.host_prefetch_queue.unfinished_tasks, 0)

    def test_native_exception_cleans_all_prepared_sessions(self):
        self.native.raise_read = True
        self.submit("a", ["a"])
        self.submit("b", ["b"])
        self.start_and_finish()
        self.assertEqual(set(self.native.ended), {"a", "b"})
        self.assertFalse(self.linker.prepared_load_sessions)
        self.assertTrue(
            all(
                entry["state"] == "failed"
                for entry in self.linker.host_prefetch_entries.values()
            )
        )

    def test_old_wheel_keeps_single_request_path(self):
        self.native.batch_get_session_prefetch_batch = None
        self.submit("a", ["a"])
        self.submit("b", ["b"])
        self.start_and_finish()
        self.assertEqual(self.native.submissions, [[["a"]], [["b"]]])
        self.assertEqual(self.linker.session_refcounts, {"a": 1, "b": 1})

    def test_explicit_disable_keeps_single_request_path(self):
        with envs.SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING.override(False):
            self.submit("a", ["a"])
            self.submit("b", ["b"])
            self.start_and_finish()
        self.assertEqual(self.native.submissions, [[["a"]], [["b"]]])
        self.assertEqual(self.linker.session_refcounts, {"a": 1, "b": 1})

    def test_unset_defaults_to_single_request_path_with_new_wheel(self):
        class SingleRequestQueue(Queue):
            def qsize(self):
                raise AssertionError("disabled worker must not inspect batch size")

            def get_nowait(self):
                raise AssertionError("disabled worker must not drain queued requests")

        self.linker.host_prefetch_queue = SingleRequestQueue()
        with envs.SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING.override(True):
            envs.SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING.clear()
            self.assertFalse(envs.SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING.is_set())
            self.assertFalse(envs.SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING.get())
            self.submit("a", ["a"])
            self.submit("b", ["b"])
            self.start_and_finish()
        self.assertEqual(self.native.submissions, [[["a"]], [["b"]]])
        self.assertEqual(self.linker.session_refcounts, {"a": 1, "b": 1})

    def test_shared_key_remains_until_both_requests_release(self):
        self.submit("a", ["shared", "a"])
        self.submit("b", ["shared", "b"])
        self.start_and_finish()
        self.assertEqual(self.linker.session_refcounts["shared"], 2)
        self.linker.cancel_host_prefetch("a")
        self.assertNotIn("shared", self.native.ended)
        self.assertEqual(self.linker.session_refcounts, {"shared": 1, "b": 1})
        self.linker.cancel_host_prefetch("b")
        self.assertEqual(self.native.ended.count("shared"), 1)

    def test_cancelled_queued_request_is_not_submitted(self):
        self.submit("a", ["a"])
        self.submit("b", ["b"])
        self.linker.cancel_host_prefetch("a")
        self.start_and_finish()
        self.assertEqual(self.native.submissions, [[["b"]]])
        self.assertEqual(self.linker.session_refcounts, {"b": 1})


if __name__ == "__main__":
    unittest.main()
