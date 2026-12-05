"""Exercise ingress through run_batch, including isolation and result publication."""

import contextvars
import dataclasses
import queue
import threading
import unittest
from collections import deque
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import sglang.srt.managers.scheduler as scheduler_module  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (  # noqa: E402
    PreparedHostPrefetch,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


@dataclasses.dataclass
class Batch:
    forward_mode: ForwardMode = ForwardMode.EXTEND
    spec_algorithm: object = None
    sampling_info: object = None
    req_pool_indices: object = dataclasses.field(
        default_factory=lambda: torch.tensor([0])
    )
    seq_lens: object = dataclasses.field(default_factory=lambda: torch.tensor([4]))
    seq_lens_cpu: object = None
    seq_lens_sum: int = 4
    input_ids: object = dataclasses.field(default_factory=lambda: torch.tensor([1]))
    spec_info: object = None
    out_cache_loc: object = None
    reqs: list = dataclasses.field(default_factory=list)
    is_extend_in_batch: bool = True
    return_logprob: bool = False
    return_hidden_states: bool = False

    def copy(self):
        return dataclasses.replace(self)


class Request:
    mm_inputs = input_embeds = session_id = session_params = None
    lora_id = positional_embed_overrides = None
    sampling_params = SimpleNamespace()

    def __init__(self, rid):
        self.rid = rid


def make_scheduler(*, overlap=True, spec=True, mode=ForwardMode.EXTEND):
    from concurrent.futures import ThreadPoolExecutor

    scheduler = Scheduler.__new__(Scheduler)
    events = []
    streams = threading.local()
    streams.current = "schedule"

    @contextmanager
    def stream_context(stream):
        previous = getattr(streams, "current", None)
        streams.current = stream.name
        try:
            yield
        finally:
            streams.current = previous

    def note(name, *args):
        events.append(
            (name, threading.get_ident(), getattr(streams, "current", None), *args)
        )

    def stream(name):
        return SimpleNamespace(
            name=name,
            wait_stream=lambda source: note("wait", name, source.name),
        )

    scheduler.enable_overlap = overlap
    scheduler.enable_dp_attention = False
    scheduler.require_mlp_sync = False
    scheduler.enable_unified_memory = False
    scheduler.enable_pdmux = False
    scheduler._forward_ingress_enabled = True
    scheduler.enable_waiting_queue_dfs_prefetch = True
    scheduler._bg_error = None
    scheduler.forward_ct = 0
    scheduler._sched_idled = False
    scheduler.scripted_scheduler_hook = None
    scheduler.profiler_manager = MagicMock()
    scheduler.forward_sleep_time = None
    scheduler.disaggregation_mode = scheduler_module.DisaggregationMode.NULL
    scheduler.is_generation = True
    scheduler.device = "cpu"
    scheduler.forward_stream = stream("forward")
    scheduler.schedule_stream = stream("schedule")
    scheduler.device_module = SimpleNamespace(
        StreamContext=stream_context,
        Event=lambda: SimpleNamespace(record=lambda **_kwargs: None),
    )
    scheduler.forward_stream_ctx = stream_context(scheduler.forward_stream)
    scheduler.copy_stream = stream("copy")
    scheduler.copy_stream_ctx = stream_context(scheduler.copy_stream)
    scheduler._confidence_budget_prepare = None
    scheduler.batch_record_buf = [None, None]
    scheduler.batch_record_ct = 0
    scheduler.future_map = SimpleNamespace(
        resolve_seq_lens_cpu=lambda _batch: note("resolve_lens"),
        publish=lambda *_args, **_kwargs: note("publish"),
    )
    scheduler._relay_forward_payload = lambda *_args: note("relay")
    scheduler._maybe_report_active_ranks = lambda: None
    scheduler._copy_auxiliary_output_to_cpu = lambda *_args: None
    scheduler.update_cache_from_scheduler = lambda *_args: note("cache_update")
    scheduler._advance_pending_grammar = lambda: note("grammar_barrier")
    scheduler._forward_launch_executor = ThreadPoolExecutor(max_workers=1)
    scheduler._forward_launch_future = None
    scheduler._forward_deferred_reqs = []
    scheduler.return_health_check_ipcs = []
    scheduler.server_args = SimpleNamespace(enable_dp_attention=False)
    scheduler.request_receiver = SimpleNamespace(
        ingress_sync_groups=lambda: [], recv_requests=lambda: []
    )
    scheduler.handle_generate_request = lambda req: note("receive", req.rid)
    scheduler._request_bg_prefetch_epoch = lambda: note("prefetch")
    scheduler._log_waiting_queue_prefetch_event = lambda *_args: None
    scheduler._trace_prefill_reqs = lambda *_args, **_kwargs: None
    scheduler.tree_cache = MagicMock()
    scheduler.result_queue = deque()
    algorithm = SimpleNamespace(
        is_none=lambda: not spec, supports_grammar_overlap=lambda: True
    )
    sampling = SimpleNamespace()
    sampling.copy_for_forward = lambda: SimpleNamespace(orchestrator=None)
    batch = Batch(forward_mode=mode, spec_algorithm=algorithm, sampling_info=sampling)
    keep_alive = object()
    result = SimpleNamespace(
        extra_keep_alive_refs=[keep_alive],
        delay_sample_func=None,
        copy_to_cpu=lambda **_kwargs: note("copy_to_cpu"),
        next_draft_input=SimpleNamespace(dsa_topk_indices=None),
        new_seq_lens=torch.tensor([5]),
        has_sampled_token_ids=True,
    )
    scheduler.spec_algorithm = algorithm
    scheduler.model_worker = SimpleNamespace(
        forward_batch_generation=lambda *_args, **_kwargs: result
    )
    return scheduler, batch, result, events, note


class TestOverlapIngressLifecycle(unittest.TestCase):
    def run_batch(self, scheduler, batch):
        with patch.object(scheduler_module, "resolve_forward_inputs"), patch.object(
            scheduler_module, "TokenizedGenerateReqInput", Request
        ), patch.object(scheduler_module, "_is_hip", True):
            return scheduler.run_batch(batch)

    def test_request_reaches_background_submission_before_forward_returns(self):
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                s, batch, result, events, note = make_scheduler(
                    overlap=overlap, spec=False
                )
                owner = threading.get_ident()
                started, submitted = threading.Event(), threading.Event()
                s._bg_condition = threading.Condition()
                s._bg_requested_epoch = s._bg_completed_epoch = 0
                s._bg_stop_flag = False
                s._bg_prefetch_jobs, s._bg_prefetch_acks = queue.Queue(), queue.Queue()
                s._bg_pending_prefetch_jobs, s._bg_prefetch_join_age = {}, {}
                s._bg_prefetch_rooms = None
                s._bg_attn_cp_cpu_group = s._bg_attn_tp_cpu_group = None
                s.enable_hicache_storage = False

                def submit(rid, _transfers):
                    note("submit", rid)
                    submitted.set()
                    return True

                job = PreparedHostPrefetch(
                    rid="queued-during-forward",
                    locally_eligible=True,
                    transfers=(),
                    cache_linker=SimpleNamespace(submit_host_prefetch=submit),
                    cancelled=threading.Event(),
                )
                prepared = SimpleNamespace(
                    rid=job.rid,
                    prefill_attempt_count=0,
                    init_next_round_input=lambda *_args, **_kwargs: note("lookup"),
                )
                s.tree_cache.prepare_external_linker_prefetch = lambda _req: job
                s.handle_generate_request = lambda _req: Scheduler._prefetch_kvcache(
                    s, prepared
                )
                s._request_bg_prefetch_epoch = (
                    lambda: Scheduler._request_bg_prefetch_epoch(s)
                )
                s._bg_thread = threading.Thread(target=s._bg_worker_loop)
                sent = False

                def receive():
                    nonlocal sent
                    if not sent and started.is_set():
                        sent = True
                        return [Request(job.rid)]
                    return []

                def forward(_batch, **_kwargs):
                    started.set()
                    self.assertTrue(submitted.wait(timeout=2))
                    note("forward_return")
                    return result

                s.request_receiver.recv_requests = receive
                s.model_worker.forward_batch_generation = forward
                try:
                    with patch(
                        "torch.distributed.get_rank", return_value=0
                    ), patch.object(
                        scheduler_module, "DAS_PREFETCH_TRACE_ENABLED", False
                    ):
                        s._bg_thread.start()
                        self.run_batch(s, batch)
                        self.assertEqual(
                            s._bg_prefetch_acks.get(timeout=2), (job, True)
                        )
                finally:
                    with s._bg_condition:
                        s._bg_stop_flag = True
                        s._bg_condition.notify()
                    s._bg_thread.join(timeout=3)
                    s._forward_launch_executor.shutdown(wait=True)
                self.assertFalse(s._bg_thread.is_alive())
                self.assertIsNone(s._bg_error)
                names = [e[0] for e in events]
                self.assertLess(names.index("lookup"), names.index("submit"))
                self.assertLess(names.index("submit"), names.index("forward_return"))
                self.assertEqual(next(e[1] for e in events if e[0] == "lookup"), owner)
                self.assertNotEqual(
                    next(e[1] for e in events if e[0] == "submit"), owner
                )

    def test_prefill_preserves_publication_isolation_and_stream_order(self):
        for overlap in (False, True):
            for spec in (False, True):
                with self.subTest(overlap=overlap, spec=spec):
                    s, batch, result, events, note = make_scheduler(
                        overlap=overlap, spec=spec
                    )
                    owner = threading.get_ident()
                    original_sampling = batch.sampling_info
                    original_mode = batch.forward_mode
                    original_lengths = batch.seq_lens
                    marker = object()
                    s.result_queue.append(marker)
                    started, received = threading.Event(), threading.Event()
                    context_value = contextvars.ContextVar("ingress-test")
                    context_value.set("scheduler-context")

                    def forward(working_batch, **kwargs):
                        self.assertEqual(context_value.get(), "scheduler-context")
                        if overlap or spec:
                            self.assertIsNot(
                                working_batch.sampling_info, original_sampling
                            )
                        else:
                            self.assertIs(
                                working_batch.sampling_info, original_sampling
                            )
                        note("forward")
                        started.set()
                        self.assertTrue(received.wait(timeout=2))
                        self.assertEqual(list(s.result_queue), [marker])
                        if spec:
                            working_batch.forward_mode = ForwardMode.TARGET_VERIFY
                            working_batch.seq_lens = torch.tensor([99])
                        if "on_publish" in kwargs:
                            kwargs["on_publish"](result.new_seq_lens)
                            kwargs["grammar_barrier"]()
                        return result

                    sent = False

                    def receive():
                        nonlocal sent
                        if not sent and started.is_set():
                            sent = True
                            return [Request("during-forward")]
                        return []

                    s.model_worker.forward_batch_generation = forward
                    s.request_receiver.recv_requests = receive
                    s._request_bg_prefetch_epoch = lambda: (
                        note("prefetch"),
                        received.set(),
                    )
                    try:
                        self.assertIs(self.run_batch(s, batch), result)
                    finally:
                        s._forward_launch_executor.shutdown(wait=True)
                    self.assertIs(batch.sampling_info, original_sampling)
                    self.assertEqual(batch.forward_mode, original_mode)
                    self.assertEqual(list(s.result_queue), [marker])
                    self.assertTrue(
                        all(
                            e[1] == owner and e[2] == "schedule"
                            for e in events
                            if e[0] in ("receive", "prefetch")
                        )
                    )
                    forward_event = next(e for e in events if e[0] == "forward")
                    self.assertNotEqual(forward_event[1], owner)
                    self.assertEqual(forward_event[2], "forward")
                    waits = [e for e in events if e[0] == "wait"]
                    self.assertEqual(waits[0][1], owner)
                    self.assertEqual(waits[0][3:], ("forward", "schedule"))
                    self.assertEqual(len(waits), 1 if overlap else 2)
                    publishes = [e for e in events if e[0] == "publish"]
                    self.assertEqual(len(publishes), int(overlap))
                    if overlap:
                        self.assertIs(batch.seq_lens, original_lengths)
                        self.assertIn(
                            result.extra_keep_alive_refs[0],
                            s.batch_record_buf[s.batch_record_ct],
                        )
                        self.assertEqual(
                            publishes[0][1], forward_event[1] if spec else owner
                        )
                    elif spec:
                        self.assertIs(batch.seq_lens, result.new_seq_lens)

    def test_decode_and_disabled_ingress_use_direct_worker_without_polling(self):
        for overlap in (False, True):
            for disabled in (False, True):
                with self.subTest(overlap=overlap, disabled=disabled):
                    s, batch, result, events, note = make_scheduler(
                        overlap=overlap,
                        mode=ForwardMode.EXTEND if disabled else ForwardMode.DECODE,
                    )
                    s._forward_ingress_enabled = not disabled
                    batch.is_extend_in_batch = False
                    s.request_receiver.recv_requests = MagicMock(
                        side_effect=AssertionError("decode polled ingress")
                    )
                    s._forward_launch_executor.submit = MagicMock(
                        side_effect=AssertionError("decode used executor")
                    )
                    owner = threading.get_ident()

                    def forward(_batch, **kwargs):
                        note("forward")
                        if "on_publish" in kwargs:
                            kwargs["on_publish"](result.new_seq_lens)
                        return result

                    s.model_worker.forward_batch_generation = forward
                    try:
                        self.assertIs(self.run_batch(s, batch), result)
                    finally:
                        s._forward_launch_executor.shutdown(wait=True)
                    self.assertEqual(
                        next(e[1] for e in events if e[0] == "forward"), owner
                    )
                    s.request_receiver.recv_requests.assert_not_called()
                    s._forward_launch_executor.submit.assert_not_called()

    def test_dp_idle_and_decode_ranks_follow_global_extend_flag(self):
        for overlap in (False, True):
            for mode in (ForwardMode.EXTEND, ForwardMode.IDLE, ForwardMode.DECODE):
                with self.subTest(overlap=overlap, mode=mode):
                    s, batch, result, events, _note = make_scheduler(
                        overlap=overlap, mode=mode
                    )
                    s.require_mlp_sync = True
                    s._forward_with_waiting_queue_ingress = MagicMock(
                        return_value=result
                    )
                    try:
                        with patch(
                            "torch.distributed.all_reduce",
                            side_effect=AssertionError(
                                "mode gating added a collective"
                            ),
                        ):
                            self.run_batch(s, batch)
                    finally:
                        s._forward_launch_executor.shutdown(wait=True)
                    s._forward_with_waiting_queue_ingress.assert_called_once()

    def test_ingress_error_does_not_restore_batch_while_worker_uses_it(self):
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                s, batch, result, _events, _note = make_scheduler(overlap=overlap)
                original_sampling = batch.sampling_info
                started, release = threading.Event(), threading.Event()

                def forward(working_batch, **_kwargs):
                    started.set()
                    self.assertTrue(release.wait(timeout=3))
                    self.assertIsNot(working_batch.sampling_info, original_sampling)
                    return result

                def receive():
                    if started.is_set():
                        raise ValueError("receive failed")
                    return []

                s.model_worker.forward_batch_generation = forward
                s.request_receiver.recv_requests = receive
                try:
                    with self.assertRaisesRegex(ValueError, "receive failed"):
                        self.run_batch(s, batch)
                    self.assertIsNot(batch.sampling_info, original_sampling)
                finally:
                    release.set()
                    s._forward_launch_executor.shutdown(wait=True)
                self.assertIs(batch.sampling_info, original_sampling)

    def test_worker_exception_restores_isolation_and_keeps_result_queue(self):
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                s, batch, _result, _events, _note = make_scheduler(overlap=overlap)
                sampling, mode, lengths = (
                    batch.sampling_info,
                    batch.forward_mode,
                    batch.seq_lens,
                )
                marker = object()
                s.result_queue.append(marker)

                def forward(working_batch, **kwargs):
                    working_batch.forward_mode = ForwardMode.TARGET_VERIFY
                    working_batch.seq_lens = torch.tensor([999])
                    if "on_publish" in kwargs:
                        kwargs["on_publish"](working_batch.seq_lens)
                    raise ValueError("worker failed")

                s.model_worker.forward_batch_generation = forward
                try:
                    with self.assertRaisesRegex(ValueError, "worker failed"):
                        self.run_batch(s, batch)
                finally:
                    s._forward_launch_executor.shutdown(wait=True)
                self.assertIs(batch.sampling_info, sampling)
                self.assertIs(batch.seq_lens, lengths)
                self.assertEqual(batch.forward_mode, mode)
                self.assertEqual(list(s.result_queue), [marker])

    def test_overlap_replays_controls_before_new_input_and_processes_result_once(self):
        s, batch, result, events, note = make_scheduler(spec=False)
        started, received = threading.Event(), threading.Event()
        control, later = object(), Request("after-control")
        s.gracefully_exit = False
        s._engine_paused = False
        s.running_batch = s.last_batch = None
        s.get_next_batch_to_run = MagicMock(
            side_effect=[
                SimpleNamespace(running_batch=None, batch_to_run=batch),
                SimpleNamespace(running_batch=None, batch_to_run=None),
            ]
        )
        s.is_disable_overlap_for_batch = lambda *_args, **_kwargs: False
        s._apply_war_barrier = lambda: note("war")
        s.launch_batch_sample_if_needed = lambda *_args: None

        def forward(_batch, **_kwargs):
            started.set()
            self.assertTrue(received.wait(timeout=2))
            note("forward_return")
            return result

        sent = False

        def receive():
            nonlocal sent
            if not sent and started.is_set():
                sent = True
                return [Request("before-control"), control, later]
            if sent:
                note("fresh_receive")
            return []

        def process(requests):
            if requests:
                self.assertEqual(requests, [control, later])
                self.assertEqual(len(s.result_queue), 1)
                note("replay")

        def process_result(_batch, output):
            self.assertIs(output, result)
            note("result")
            s.gracefully_exit = True

        s.model_worker.forward_batch_generation = forward
        s.request_receiver.recv_requests = receive
        s.process_input_requests = process
        s.process_batch_result = process_result
        s._request_bg_prefetch_epoch = lambda: (note("prefetch"), received.set())
        try:
            with patch.object(scheduler_module, "resolve_forward_inputs"), patch.object(
                scheduler_module, "TokenizedGenerateReqInput", Request
            ), patch.object(scheduler_module, "_is_hip", True):
                s.event_loop_overlap()
        finally:
            s._forward_launch_executor.shutdown(wait=True)
        names = [e[0] for e in events]
        self.assertEqual(
            [e[3] for e in events if e[0] == "receive"], ["before-control"]
        )
        self.assertLess(names.index("forward_return"), names.index("war"))
        self.assertLess(names.index("war"), names.index("replay"))
        # A poll may race host return within ingress; only compare the fresh
        # receive after replay, whose normal event-loop placement is fixed.
        self.assertEqual(names[names.index("replay") + 1], "fresh_receive")
        self.assertEqual(names.count("result"), 1)
        self.assertFalse(s.result_queue)
        self.assertFalse(s._forward_deferred_reqs)

    def test_pd_prefill_keeps_cached_prefix_send_before_forward(self):
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                s, batch, result, events, note = make_scheduler(
                    overlap=overlap, spec=False
                )
                s.disaggregation_mode = scheduler_module.DisaggregationMode.PREFILL
                batch.reqs = [object()]
                s.maybe_send_cached_prefix_chunk = lambda _req: note("prefix_send")
                s.model_worker.forward_batch_generation = lambda *_args, **_kwargs: (
                    note("forward"),
                    result,
                )[1]
                try:
                    self.run_batch(s, batch)
                finally:
                    s._forward_launch_executor.shutdown(wait=True)
                names = [event[0] for event in events]
                self.assertLess(names.index("prefix_send"), names.index("forward"))

    def test_empty_ingress_poll_waits_for_completion_instead_of_sleeping(self):
        s, batch, result, _events, _note = make_scheduler()
        started, polled = threading.Event(), threading.Event()

        def forward(_batch, **kwargs):
            started.set()
            self.assertTrue(polled.wait(timeout=2))
            kwargs["on_publish"](result.new_seq_lens)
            return result

        def receive():
            if started.is_set():
                polled.set()
            return []

        s.model_worker.forward_batch_generation = forward
        s.request_receiver.recv_requests = receive
        try:
            with patch.object(
                scheduler_module.time,
                "sleep",
                side_effect=AssertionError("fixed sleep adds latency"),
            ):
                self.run_batch(s, batch)
        finally:
            s._forward_launch_executor.shutdown(wait=True)

    @unittest.skipUnless(
        torch.cuda.is_available(), "CUDA/HIP stream check needs a device"
    )
    def test_device_stream_dependencies_and_publication(self):
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                s, batch, result, _events, _note = make_scheduler(overlap=overlap)
                s.device = "cuda"
                s.device_module = torch.cuda
                s.tp_worker = SimpleNamespace(gpu_id=0)
                s.forward_stream = torch.cuda.Stream()
                s.schedule_stream = torch.cuda.Stream()
                s.copy_stream = torch.cuda.Stream()
                s.forward_stream_ctx = torch.cuda.stream(s.forward_stream)
                s.copy_stream_ctx = torch.cuda.stream(s.copy_stream)
                started, received = threading.Event(), threading.Event()
                published = torch.cuda.Event()
                publication_streams = []
                device_output = torch.empty((256, 256), device="cuda")
                with torch.cuda.stream(s.schedule_stream):
                    left = torch.full((256, 256), 2.0, device="cuda")
                    right = torch.full((256, 256), 3.0, device="cuda")

                def forward(_batch, **kwargs):
                    self.assertEqual(torch.cuda.current_stream(), s.forward_stream)
                    torch.mm(left, right, out=device_output)
                    started.set()
                    self.assertTrue(received.wait(timeout=2))
                    if "on_publish" in kwargs:
                        kwargs["on_publish"](result.new_seq_lens)
                    return result

                def publish(*_args, **_kwargs):
                    publication_streams.append(torch.cuda.current_stream())
                    published.record()

                sent = False
                ingress_allocations = []

                def receive():
                    nonlocal sent
                    if started.is_set() and not sent:
                        sent = True
                        self.assertEqual(torch.cuda.current_stream(), s.schedule_stream)
                        ingress_allocations.append(
                            torch.ones((256, 256), device="cuda")
                        )
                        return [Request("device-ingress")]
                    return []

                host_output = []
                result.copy_to_cpu = lambda **_kwargs: host_output.append(
                    device_output.cpu()
                )
                s.future_map.publish = publish
                s.model_worker.forward_batch_generation = forward
                s.request_receiver.recv_requests = receive
                s._request_bg_prefetch_epoch = received.set
                try:
                    with torch.cuda.stream(s.schedule_stream):
                        self.run_batch(s, batch)
                finally:
                    s._forward_launch_executor.shutdown(wait=True)
                self.assertEqual(len(host_output), 1)
                self.assertTrue(
                    torch.equal(host_output[0], torch.full((256, 256), 1536.0))
                )
                if overlap:
                    self.assertEqual(publication_streams, [s.forward_stream])
                    self.assertTrue(published.query())
                else:
                    self.assertEqual(publication_streams, [])
                s.schedule_stream.synchronize()


if __name__ == "__main__":
    unittest.main()
