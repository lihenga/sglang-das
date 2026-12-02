"""CPU tests with synthetic procfs, including real cross-process subscription."""

import argparse
import ast
import importlib.util
import multiprocessing
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_ROOT = Path(__file__).parents[4]
_STORE = _ROOT / "python/sglang/srt/mem_cache/storage/mooncake_store"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mount = _load(
    "sglang.srt.mem_cache.storage.mooncake_store.dfs_mount_health",
    _STORE / "dfs_mount_health.py",
)
health = _load("mount_test_dfs_health", _STORE / "dfs_health.py")
ci = _load("mount_test_ci_register", _ROOT / "python/sglang/test/ci/ci_register.py")
ci.register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CONFIG = {"probe_interval_s": 5, "failure_threshold": 2, "success_threshold": 2}


def _rank_fetch(endpoint, queue):
    subscriber = mount.MountHealthSubscriber(
        endpoint, "/dfs/path", CONFIG, lambda _: None
    )
    queue.put(
        (os.getpid(), subscriber._fetch(), [t.name for t in threading.enumerate()])
    )


class MountInspectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.mounts = self.root / "mounts"
        self.proc = self.root / "storage"
        self.proc.mkdir()
        self.mounts.write_text("highP_paraCache01 /dfs storage rw 0 0\n")
        self.storage("123", "paraCache01", "highP\n")

    def storage(self, number, name, content):
        directory = self.proc / number / name
        directory.mkdir(parents=True, exist_ok=True)
        if content is not None:
            (directory / "sysname").write_text(content)
        return directory

    def inspect(self, root="/dfs/path"):
        return mount.check_mount_once(
            mount.split_dfs_path(root), str(self.mounts), str(self.proc)
        )

    def test_normalizes_and_splits_without_filesystem_access(self):
        self.assertEqual(
            mount.split_dfs_path("//dir1//dir2/dir3/"),
            ("/dir1", "/dir1/dir2", "/dir1/dir2/dir3"),
        )
        with self.assertRaises(ValueError):
            mount.split_dfs_path("")
        with self.assertRaises(ValueError):
            mount.split_dfs_path("relative/path")

    def test_each_ancestor_and_all_supported_types(self):
        for point in ("/dfs", "/dfs/path", "/dfs/path/child"):
            for fs_type in (
                "parastor",
                "storage",
                "kingstorage",
                "hdcfs",
                "storage_uni",
            ):
                with self.subTest(point=point, fs_type=fs_type):
                    self.mounts.write_text(
                        f"highP_paraCache01 {point} {fs_type} rw 0 0\n"
                    )
                    self.assertEqual(
                        self.inspect("/dfs/path/child").status, mount.PRESENT
                    )

    def test_local_child_does_not_hide_parent(self):
        self.mounts.write_text(
            "highP_paraCache01 /dfs storage rw 0 0\n/dev/local /dfs/path ext4 rw 0 0\n"
        )
        self.assertEqual(self.inspect().status, mount.PRESENT)

    def test_similar_prefix_and_system_root_are_not_evidence(self):
        for point in ("/df", "/dfs/path2", "/"):
            self.mounts.write_text(f"highP_paraCache01 {point} storage rw 0 0\n")
            self.assertEqual(self.inspect().status, mount.MISSING)

    def test_escaped_fields_and_duplicate_mount_records(self):
        record = "highP_paraCache01 /dfs\\040path storage rw 0 0\n"
        self.mounts.write_text(
            record + record + "/dev/local /dfs\\040path ext4 rw 0 0\n"
        )
        self.assertEqual(self.inspect("/dfs path/child").status, mount.PRESENT)

    def test_source_replaced_between_rounds_is_accepted(self):
        self.assertEqual(self.inspect().status, mount.PRESENT)
        self.mounts.write_text("new_system_new_cache /dfs hdcfs rw 0 0\n")
        self.storage("999", "new_cache", "new_system\n")
        self.assertEqual(self.inspect().status, mount.PRESENT)

    def test_missing_or_unreadable_sysname_is_skipped_and_logged(self):
        (self.proc / "123/paraCache01/sysname").unlink()
        with self.assertLogs(mount.logger, level="DEBUG") as logs:
            self.assertEqual(self.inspect().status, mount.MISSING)
        self.assertIn("skipped", " ".join(logs.output))
        (self.proc / "123/paraCache01/sysname").mkdir()
        with self.assertLogs(mount.logger, level="DEBUG"):
            self.assertEqual(self.inspect().status, mount.MISSING)
        self.storage("124", "paraCache01", "highP")
        self.assertEqual(self.inspect().status, mount.PRESENT)

    def test_excluded_and_nonnumeric_directories_are_ignored(self):
        self.mounts.write_text("highP_dcache /dfs storage rw 0 0\n")
        self.storage("123", "dcache", "highP")
        self.storage("not123", "dcache", "highP")
        self.assertEqual(self.inspect().status, mount.MISSING)

    def test_missing_mount_or_proc_source_and_case_sensitive_comparison(self):
        self.mounts.write_text("different_paraCache01 /dfs storage rw 0 0\n")
        self.assertEqual(self.inspect().status, mount.MISSING)
        self.mounts.write_text("HighP_paraCache01 /dfs storage rw 0 0\n")
        self.assertEqual(self.inspect().status, mount.MISSING)
        self.mounts.write_text("")
        self.assertEqual(self.inspect().status, mount.MISSING)

    def test_malformed_or_unreadable_mount_table_is_error(self):
        self.mounts.write_text("malformed\n")
        self.assertEqual(self.inspect().status, mount.ERROR)
        self.mounts.unlink()
        self.assertEqual(self.inspect().status, mount.ERROR)

    def test_no_proc_storage_is_missing(self):
        self.assertEqual(
            mount.check_mount_once(
                ("/dfs",), str(self.mounts), str(self.proc / "absent")
            ).status,
            mount.MISSING,
        )


class MountStateTest(unittest.TestCase):
    def service(self, success=2, failure=2):
        service = mount.MountHealthService()
        self.addCleanup(service.close)
        service._config = dict(
            CONFIG, success_threshold=success, failure_threshold=failure
        )
        return service

    def record(self, service, status):
        service._record_result(mount.MountCheckResult(status, "test result"))

    def test_first_success_bypasses_threshold_and_logs(self):
        service = self.service(success=10)
        self.assertFalse(service.mount_present)
        with self.assertLogs(mount.logger) as logs:
            self.record(service, mount.PRESENT)
        self.assertTrue(service.mount_present)
        self.assertIn("first_success_bypass=True", " ".join(logs.output))

    def test_first_failure_consumes_exception_then_recovery_needs_threshold(self):
        service = self.service()
        self.record(service, mount.MISSING)
        self.record(service, mount.PRESENT)
        self.assertFalse(service.mount_present)
        self.record(service, mount.PRESENT)
        self.assertTrue(service.mount_present)

    def test_failures_and_successes_are_consecutive_with_error_counted(self):
        service = self.service()
        for status in (mount.PRESENT, mount.MISSING, mount.PRESENT, mount.ERROR):
            self.record(service, status)
        self.assertTrue(service.mount_present)
        with self.assertLogs(mount.logger) as logs:
            self.record(service, mount.MISSING)
        self.assertFalse(service.mount_present)
        self.assertIn("True -> False", " ".join(logs.output))
        self.record(service, mount.PRESENT)
        self.assertFalse(service.mount_present)
        self.record(service, mount.PRESENT)
        self.assertTrue(service.mount_present)

    def test_custom_threshold_one(self):
        service = self.service(success=1, failure=1)
        for status, expected in (
            (mount.PRESENT, True),
            (mount.ERROR, False),
            (mount.PRESENT, True),
        ):
            self.record(service, status)
            self.assertEqual(service.mount_present, expected)

    def test_configuration_and_disable_gates(self):
        with patch.dict(os.environ, {"MOONCAKE_DFS_FS_ADAPTER": "posix"}, clear=True):
            self.assertTrue(mount.mount_check_enabled())
            self.assertFalse(mount.mount_check_enabled(True))
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(mount.mount_check_enabled())

    def test_cli_flag_defaults_false_and_sets_true(self):
        # Load only the annotated flag declaration, avoiding GPU/server imports.
        source = ast.parse(
            (_ROOT / "python/sglang/srt/server_args.py").read_text(encoding="utf-8")
        )
        cls = next(
            n
            for n in source.body
            if isinstance(n, ast.ClassDef) and n.name == "ServerArgs"
        )
        field = next(
            n
            for n in cls.body
            if isinstance(n, ast.AnnAssign)
            and n.target.id == "disable_mooncake_dfs_mount_check"
        )
        self.assertIs(ast.literal_eval(field.value), False)
        args_util = _load(
            "mount_arg_utils", _ROOT / "python/sglang/srt/arg_groups/arg_utils.py"
        )
        from dataclasses import make_dataclass
        from typing import Annotated

        args_cls = make_dataclass(
            "MountArgs",
            [
                (
                    "disable_mooncake_dfs_mount_check",
                    Annotated[bool, args_util.Arg(help="disable")],
                    False,
                )
            ],
        )
        parser = argparse.ArgumentParser()
        args_util.add_cli_args_from_dataclass(parser, args_cls)
        self.assertFalse(parser.parse_args([]).disable_mooncake_dfs_mount_check)
        self.assertTrue(
            parser.parse_args(
                ["--disable-mooncake-dfs-mount-check"]
            ).disable_mooncake_dfs_mount_check
        )


class _Store:
    def __init__(self):
        self.policies = []
        self.fail_close = False
        self.probes = 0
        self.read_entered = threading.Event()
        self.read_release = None

    def set_dfs_access_policy(self, read, write):
        if self.fail_close and (read, write) == (False, False):
            self.fail_close = False
            return -1
        self.policies.append((read, write))
        return 0

    def probe_dfs_read(self):
        self.probes += 1
        self.read_entered.set()
        if self.read_release is not None:
            self.read_release.wait(2)
        return 0

    def probe_dfs_write(self):
        self.probes += 1
        return 0


class MountManagerIntegrationTest(unittest.TestCase):
    def manager(self, *, deferred=False):
        store = _Store()
        manager = health.MooncakeDfsHealthManager(
            store,
            CONFIG,
            mount_root="/dfs/path",
            mount_endpoint='[12345, "test"]',
            defer_policy_application=deferred,
        )
        self.addCleanup(manager.close)
        return store, manager

    def test_initial_false_pauses_probes_and_clamps_consensus(self):
        store, manager = self.manager()
        manager.probe_once()
        manager.apply_effective_policy(True, True)
        self.assertEqual(store.probes, 0)
        self.assertEqual(manager.local_policy(), (False, False))
        self.assertEqual(store.policies[-1], (False, False))

    def test_mount_recovery_requires_fresh_io_evidence(self):
        store, manager = self.manager()
        manager._on_mount_state(True)
        manager.probe_once()
        self.assertEqual(manager.local_policy(), (False, False))
        manager.probe_once()
        self.assertEqual(manager.local_policy(), (True, True))
        manager._on_mount_state(False)
        self.assertEqual(store.policies[-1], (False, False))
        count = store.probes
        manager.probe_once()
        self.assertEqual(store.probes, count)
        manager._on_mount_state(True)
        manager.apply_effective_policy(True, True)
        manager.probe_once()
        self.assertEqual(manager.local_policy(), (False, False))
        manager.probe_once()
        self.assertEqual(manager.local_policy(), (True, True))

    def test_failed_close_retried_without_another_state_transition(self):
        store, manager = self.manager()
        manager._on_mount_state(True)
        manager.probe_once()
        manager.probe_once()
        store.fail_close = True
        # This branch records failed native updates and retries them, rather
        # than propagating the RPC error to the caller.
        with self.assertLogs(health.logger, level="WARNING"):
            manager._on_mount_state(False)
        self.assertTrue(manager._policy_dirty)
        self.assertEqual(manager.local_policy(), (False, False))
        manager._on_mount_state(False)
        self.assertEqual(store.policies[-1], (False, False))
        self.assertFalse(manager._policy_dirty)

    def test_stale_consensus_cannot_reopen_after_mount_loss(self):
        store, manager = self.manager(deferred=True)
        manager._on_mount_state(True)
        manager.probe_once()
        manager.probe_once()
        manager.apply_effective_policy(True, True)
        self.wait_for_policy(manager, (True, True))
        manager._on_mount_state(False)
        manager.apply_effective_policy(True, True)
        self.wait_for_policy(manager, (False, False))
        manager._on_mount_state(True)
        manager.apply_effective_policy(True, True)
        self.assertEqual(manager._desired_policy, (False, False))
        manager.probe_once()
        manager.apply_effective_policy(True, True)
        self.assertEqual(manager._desired_policy, (False, False))
        manager.probe_once()
        # Deferred mode still requires rank consensus after fresh recovery.
        self.assertEqual(manager._desired_policy, (False, False))
        manager.apply_effective_policy(True, True)
        self.wait_for_policy(manager, (True, True))
        self.assertEqual(store.policies[-1], (True, True))

    def wait_for_policy(self, manager, policy):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            with manager._policy_lock:
                if manager._effective_policy == policy and not manager._policy_dirty:
                    return
            time.sleep(0.005)
        self.fail(f"Native policy did not settle to {policy}")

    def test_mount_loss_coalesces_a_stuck_enable_without_blocking(self):
        store, manager = self.manager(deferred=True)
        manager._on_mount_state(True)
        manager.probe_once()
        manager.probe_once()
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)
        original = store.set_dfs_access_policy

        def slow_policy(read, write):
            if read or write:
                entered.set()
                release.wait(3)
            return original(read, write)

        store.set_dfs_access_policy = slow_policy
        manager.apply_effective_policy(True, True)
        self.assertTrue(entered.wait(1))
        started = time.monotonic()
        manager._on_mount_state(False)
        manager.apply_effective_policy(True, True)
        self.assertLess(time.monotonic() - started, 0.5)
        self.assertEqual(manager._desired_policy, (False, False))
        self.assertEqual(manager.local_policy(), (False, False))
        release.set()
        self.wait_for_policy(manager, (False, False))
        self.assertEqual(store.policies[-2:], [(True, True), (False, False)])

    def test_start_and_close_own_subscriber_lifecycle(self):
        _, manager = self.manager()
        subscriber = manager._mount_subscriber
        with patch.object(subscriber, "_fetch", return_value=True):
            manager.start()
            manager.start()
            self.assertTrue(subscriber._thread.is_alive())
            manager.close()
            self.assertFalse(subscriber._thread.is_alive())
            self.assertFalse(manager._thread.is_alive())
            with self.assertRaisesRegex(RuntimeError, "closing or closed"):
                manager.start()

    def test_late_probe_result_cannot_reopen_after_unmount_and_remount(self):
        store, manager = self.manager()
        manager._on_mount_state(True)
        store.read_release = threading.Event()
        runner = threading.Thread(target=manager.probe_once)
        runner.start()
        self.assertTrue(store.read_entered.wait(1))
        manager._on_mount_state(False)
        manager._on_mount_state(True)
        store.read_release.set()
        runner.join(2)
        self.assertFalse(runner.is_alive())
        self.assertEqual(manager.local_policy(), (False, False))
        self.assertEqual(manager.snapshot().read_successes, 0)


class HealthConfigCompatibilityTest(unittest.TestCase):
    def test_injection_copies_config_and_preserves_precedence(self):
        config = {"_mooncake_dfs_health_config": {"failure_threshold": 7}}
        args = SimpleNamespace(
            mooncake_dfs_health_probe_interval_s=8,
            mooncake_dfs_health_failure_threshold=9,
            disable_mooncake_dfs_mount_check=True,
            mooncake_dfs_mount_check_endpoint='[12345, "shared"]',
        )
        with patch.dict(os.environ, {}, clear=True):
            resolved = health.inject_dfs_health_config(config, args)
        self.assertEqual(
            resolved[health.DFS_HEALTH_CONFIG_KEY],
            {
                "probe_interval_s": 8,
                "failure_threshold": 7,
                "success_threshold": 2,
                "probe_timeout_s": 25,
            },
        )
        self.assertEqual(
            resolved["_mooncake_dfs_mount_check"],
            {"disabled": True, "endpoint": '[12345, "shared"]'},
        )
        self.assertEqual(config, {"_mooncake_dfs_health_config": {"failure_threshold": 7}})


class GlobalServiceTest(unittest.TestCase):
    def test_two_spawned_ranks_share_one_immediate_inspection(self):
        service = mount.MountHealthService()
        self.addCleanup(service.close)
        with patch.object(
            mount,
            "check_mount_once",
            return_value=mount.MountCheckResult(mount.PRESENT, "test"),
        ) as check:
            service.start()
            service.start()
            ctx = multiprocessing.get_context("spawn")
            queue = ctx.Queue()
            self.addCleanup(queue.close)
            ranks = [
                ctx.Process(target=_rank_fetch, args=(service.endpoint, queue))
                for _ in range(2)
            ]
            for rank in ranks:
                rank.start()
            results = [queue.get(timeout=10) for _ in ranks]
            for rank in ranks:
                rank.join(5)
                self.assertEqual(rank.exitcode, 0)
            self.assertTrue(all(present for _, present, _ in results))
            self.assertTrue(
                all("mooncake-dfs-mount-check" not in names for _, _, names in results)
            )
            self.assertEqual(check.call_count, 1)

    def test_subscriber_close_does_not_stop_service_and_owner_loss_fails_closed(self):
        service = mount.MountHealthService()
        self.addCleanup(service.close)
        with patch.object(
            mount,
            "check_mount_once",
            return_value=mount.MountCheckResult(mount.PRESENT, "test"),
        ):
            service.start()
            states = []
            closed = threading.Event()

            def on_state(present):
                states.append(present)
                if not present:
                    closed.set()

            subscriber = mount.MountHealthSubscriber(
                service.endpoint, "/dfs/path", CONFIG, on_state
            )
            self.addCleanup(subscriber.close)
            subscriber.start()
            other = mount.MountHealthSubscriber(
                service.endpoint, "/dfs/path", CONFIG, lambda _: None
            )
            other.start()
            other.close()
            self.assertTrue(subscriber._fetch())
            service.close()
            self.assertTrue(closed.wait(3))
            self.assertEqual(states[0], True)
            self.assertEqual(states[-1], False)

    def test_configuration_mismatch_is_reported(self):
        service = mount.MountHealthService()
        self.addCleanup(service.close)
        with patch.object(
            mount,
            "check_mount_once",
            return_value=mount.MountCheckResult(mount.PRESENT, "test"),
        ):
            service.start()
            one = mount.MountHealthSubscriber(
                service.endpoint, "/dfs/path", CONFIG, lambda _: None
            )
            self.assertTrue(one._fetch())
            two = mount.MountHealthSubscriber(
                service.endpoint, "/other/path", CONFIG, lambda _: None
            )
            with self.assertRaisesRegex(ValueError, "share a root"):
                two._fetch()

    def test_disabled_launcher_never_creates_service(self):
        with patch.dict(
            os.environ,
            {
                "MOONCAKE_DFS_FS_ADAPTER": "posix",
                "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR": "distributed_storage_backend",
            },
        ):
            with patch.object(mount, "MountHealthService") as factory:
                self.assertIsNone(
                    mount.start_mount_service(
                        SimpleNamespace(disable_mooncake_dfs_mount_check=True)
                    )
                )
                factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
