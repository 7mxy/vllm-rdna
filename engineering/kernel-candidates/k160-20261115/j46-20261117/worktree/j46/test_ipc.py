"""Regression tests for retry startup only; no GPU/model imports or requests."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
import ipc_safety as ipc
import window
import launch_runtime


class Tests(unittest.TestCase):
    def setUp(self):
        self.path,self.nonce = ipc.create_private()
        self.env = dict(TMPDIR=str(self.path),TMP=str(self.path),TEMP=str(self.path),
                        VLLM_RPC_BASE_PATH=str(self.path),J46_IPC_NONCE=self.nonce,
                        PATH=os.environ["PATH"],HOME=os.environ["HOME"],LANG="C.UTF-8")
    def tearDown(self):
        if self.path.exists():
            self.path.chmod(0o700)
            ipc.cleanup(self.env)
    def test_short_actual_uuid_constructor_and_unique_workers(self):
        paths,digest = ipc.generated_paths(self.path)
        self.assertEqual(len(paths),13)
        self.assertEqual(len(set(paths.values())),13)
        for path in paths.values():
            self.assertEqual(len(Path(path).name),36)
            self.assertLessEqual(ipc.byte_check(path),107)
        self.assertIn("tp3_notify",paths)
        self.assertEqual(len(digest),64)
    def test_overlong_generated_suffix_rejected(self):
        paths,_ = ipc.generated_paths("/tmp/"+"a"*80)
        for path in paths.values():
            with self.assertRaises(ValueError): ipc.byte_check(path)
    def test_utf8_bytes_not_characters(self):
        paths,_ = ipc.generated_paths("/tmp/"+"é"*35)
        path = next(iter(paths.values()))
        self.assertLess(len(path),107)
        self.assertGreater(len(path.encode()),107)
        with self.assertRaises(ValueError): ipc.byte_check(path)
        self.assertEqual(ipc.byte_check("/tmp/é.sock"),len("/tmp/é.sock".encode()))
    def test_worker_specific_suffix_budget(self):
        for rank in range(4):
            ipc.byte_check(str(self.path / (f"worker-tp{rank}-notify-"+"1"*36)))
        with self.assertRaises(ValueError):
            ipc.byte_check(str(self.path / ("worker-tp3-"+"x"*108)))
    def test_permissions_and_nonce(self):
        ipc.ownership(self.env)
        self.path.chmod(0o755)
        with self.assertRaises(ValueError): ipc.ownership(self.env)
        self.path.chmod(0o700)
        with self.assertRaises(ValueError): ipc.ownership(dict(self.env,J46_IPC_NONCE="other"))
    def test_path_environment_mismatch(self):
        for key in ("TMPDIR","TMP","TEMP","VLLM_RPC_BASE_PATH"):
            bad = dict(self.env)
            bad[key] = "/tmp/other"
            with self.assertRaises((ValueError,FileNotFoundError)): ipc.ownership(bad)
    def test_real_zmq_and_multiprocessing_binds_four_children(self):
        report = ipc.preflight(dict(env=self.env,argv=[sys.executable,"--version"]))
        self.assertEqual(report["platform_limit_bytes"],107)
        self.assertEqual(len(report["child_process_probes"]),4)
        for child in report["child_process_probes"]:
            self.assertEqual(child["tmpdir"],str(self.path))
            self.assertEqual(child["rpc"],str(self.path))
            self.assertEqual(child["zmq_binds"],13)
            self.assertFalse(child["torch_imported"])
            self.assertLessEqual(child["multiprocessing_path_bytes"],107)
    def test_fail_closed_before_any_service_command(self):
        with patch.object(window,"authorise",return_value={}), patch.object(window.ipc_safety,"preflight",side_effect=ValueError("overlong")), \
             patch.object(window.d,"run") as command:
            with self.assertRaisesRegex(ValueError,"overlong"):
                window.run(Path("unused"))
            command.assert_not_called()
    def test_child_early_exit_failfast(self):
        with patch.object(window.d,"health") as health:
            with self.assertRaisesRegex(RuntimeError,"exited during startup"):
                window.wait_runtime(types.SimpleNamespace(poll=lambda:1))
            health.assert_not_called()
    def test_execve_receives_short_paths_without_numerical_env_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            here = Path(temp)
            (here / "attempt").mkdir()
            (here / "attempt/state.json").write_text(json.dumps(dict(restoration_armed=True,maintenance_authorised=True)))
            env = dict(self.env)
            for key in ("ARM_OUT","DSV4_K160_PROOF_DIR","DSV4_CORRECTNESS_PROOF_DIR","TRITON_CACHE_DIR","VLLM_CACHE_ROOT","XDG_CACHE_HOME","TORCH_EXTENSIONS_DIR"):
                env[key] = str(here/key)
            env["VLLM_DSV4_CANONICAL_PREFILL_INDICES"] = "1"
            (here / "runtime-command.json").write_text(json.dumps(dict(env=env,argv=[sys.executable,"--version"])))
            with patch.object(launch_runtime,"HERE",here),patch.object(launch_runtime.os,"execve") as execute:
                launch_runtime.main()
                actual = execute.call_args.args[2]
                self.assertEqual(actual,env)
                self.assertEqual(actual["TMPDIR"],actual["VLLM_RPC_BASE_PATH"])
    def test_cleanup_only_attempt_owned_directory(self):
        with tempfile.TemporaryDirectory() as other:
            keep = Path(other)/"untouched"
            keep.write_text("safe")
            (self.path / "external-link").symlink_to(other,target_is_directory=True)
            ipc.cleanup(self.env)
            self.assertEqual(keep.read_text(),"safe")
            self.assertFalse(self.path.exists())
    def test_inactive_extra_ipc_modes_fail_closed_if_selected(self):
        with self.assertRaises(ValueError):
            ipc.preflight(dict(env=self.env,argv=["python","--kv-transfer-config","{} "]))


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    files = [HERE/name for name in ("ipc_safety.py","launch_runtime.py","window.py","test_ipc.py")]
    (ROOT / "ipc-validation.json").write_text(json.dumps(dict(passed=result.wasSuccessful(),tests=result.testsRun,
        errors=len(result.errors),failures=len(result.failures),torch_imported="torch" in sys.modules,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
