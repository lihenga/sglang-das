import argparse
import inspect
import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.arg_utils import namespace_of
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestExternalLinkerConfig(unittest.TestCase):
    def test_cli_preserves_dfs_only_replica_policy(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        config = '{"memory_replica_num":0,"dfs_replica_num":1}'
        args = ServerArgs.from_cli_args(
            parser.parse_args(
                [
                    "--model-path",
                    "dummy",
                    "--enable-unified-cache-external-linker",
                    "--unified-cache-external-linker-config",
                    config,
                ]
            )
        )
        self.assertEqual(args.unified_cache_external_linker_config, config)
        self.assertEqual(
            namespace_of(ServerArgs)["unified_cache_external_linker_config"],
            "memory",
        )
        self.assertEqual(
            list(inspect.signature(ServerArgs).parameters)[-1],
            "unified_cache_external_linker_config",
        )

    def test_config_requires_external_linker(self):
        args = SimpleNamespace(
            unified_cache_external_linker_config='{"dfs_replica_num":1}',
            enable_unified_cache_external_linker=False,
        )
        with self.assertRaisesRegex(ValueError, "requires.*external-linker"):
            ServerArgs._handle_hicache(args)

    def test_external_linker_accepts_dfs_only_config(self):
        args = SimpleNamespace(
            unified_cache_external_linker_config='{"memory_replica_num":0,"dfs_replica_num":1}',
            enable_unified_cache_external_linker=True,
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
        )
        ServerArgs._handle_hicache(args)


if __name__ == "__main__":
    unittest.main()
