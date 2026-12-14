"""CPU resource regressions, including real former EFBIG and512MiB allocation."""
import copy
import hashlib
import io
import json
from pathlib import Path
import resource
import sys
import tempfile
import types
import unittest
from unittest.mock import patch,Mock

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
import resource_preflight as r
from bounded_log import BoundedLog,RotatedWriter
import window


class Tests(unittest.TestCase):
    def command(self): return json.loads((HERE/"runtime-command.json").read_text())
    def test_actual_source_shared_geometry(self):
        result=r.required_bytes(self.command())
        self.assertEqual(result["required_bytes"],402657280)
        self.assertEqual(result["world"],4)
    def test_actual512mib_child_ftruncate_and_reservation_then_cleanup(self):
        result=r.child_probe(self.command(),402657280,force_limit=512*1024**2)
        self.assertTrue(result["ok"],result)
        self.assertEqual(result["fsize"],[536870912,536870912])
        self.assertGreaterEqual(result["reserved_bytes"],402657280)
        self.assertTrue(result["resources_cleaned"])
        self.assertFalse(Path(result["directory"]).exists())
        self.assertFalse(result["torch_imported"])
    def test_former256mib_failure_reproduces_efbig_and_cleans_up(self):
        result=r.child_probe(self.command(),402657280,expected=256*1024**2,force_limit=256*1024**2)
        self.assertFalse(result["ok"])
        self.assertEqual(result["errno"],27)
        self.assertTrue(result["resources_cleaned"])
        self.assertFalse(Path(result["directory"]).exists())
    def test_child_inheritance_mismatch_is_not_success(self):
        result=r.child_probe(self.command(),4096,expected=512*1024**2,force_limit=256*1024**2)
        self.assertFalse(result["ok"])
        self.assertEqual(result["fsize"],[268435456,268435456])
        self.assertTrue(result["resources_cleaned"])
    def test_actual_context_required_not_a_cli_claim(self):
        with self.assertRaisesRegex(RuntimeError,"actual j46-profile"):
            r.preflight(self.command(),None,ROOT)
    def test_infinity_and_finite_comparisons(self):
        self.assertTrue(r.at_least(resource.RLIM_INFINITY,1024))
        self.assertTrue(r.at_least(2048,1024))
        self.assertFalse(r.at_least(512,1024))
        self.assertFalse(r.at_least(1024,resource.RLIM_INFINITY))
        r.validate_pair((1024,1048576),"1024","1048576","NOFILE")
        with self.assertRaises(RuntimeError): r.validate_pair((512,1048576),"1024","1048576","NOFILE")
        with self.assertRaises(RuntimeError): r.validate_pair((1024,4096),"1024","1048576","NOFILE")
    def test_rotated_log_independent_of_fsize(self):
        before=resource.getrlimit(resource.RLIMIT_FSIZE)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"server.log"
            writer=RotatedWriter(path,16)
            data=bytes(range(65));writer.write(data);writer.close()
            kept=path.with_name("server.log.1").read_bytes()+path.read_bytes()
            self.assertLessEqual(len(kept),32)
            self.assertEqual(kept,data[-len(kept):])
            self.assertEqual(writer.total,65)
        self.assertEqual(resource.getrlimit(resource.RLIMIT_FSIZE),before)
    def test_stream_log_drains_and_bounds_tail(self):
        with tempfile.TemporaryDirectory() as temp:
            drain=BoundedLog(io.BytesIO(b"hello"*100),Path(temp)/"server.log",32).start()
            report=drain.close()
            self.assertEqual(report["total_bytes"],500)
            self.assertEqual(report["max_retained_bytes"],64)
            self.assertLessEqual(sum(p.stat().st_size for p in Path(temp).iterdir()),64)
    def test_zero_log_budget_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError): RotatedWriter(Path(temp)/"x",0)
    def test_resource_failure_before_arm_or_stop(self):
        import request_case
        with tempfile.TemporaryDirectory() as temp:
            here=Path(temp)
            for name in ("runtime-command.json","measurement-plan.json","runtime-source-manifest.json"):
                shutil_value=(HERE/name).read_text() if name!="runtime-source-manifest.json" else "[]"
                (here/name).write_text(shutil_value)
            with patch.object(window,"HERE",here),patch.object(window,"ATTEMPT",here/"attempt"), \
                 patch.object(window,"authorise",return_value={}),patch.object(window.ipc_safety,"preflight",return_value={}), \
                 patch.object(request_case,"audit_server",return_value={}),patch.object(window,"verify_pins"), \
                 patch.object(window,"require_supervision",return_value={}),patch.object(window,"current_j40",return_value=True), \
                 patch.object(window.d,"foreign_gpu_processes",return_value=[]),patch.object(window.d,"idle"), \
                 patch.object(window,"atomic"),patch.object(window.socket,"socket"),patch.object(window.d,"run") as calls, \
                 patch.object(r,"preflight",side_effect=RuntimeError("wrong resource limit")):
                with self.assertRaisesRegex(RuntimeError,"wrong resource limit"):
                    window.run(Path("unused"))
                self.assertFalse((here/"attempt").exists())
                self.assertFalse(any(call.args[0][:3]==["systemctl","--user","stop"] for call in calls.call_args_list))
    def test_recovery_separate_unit_and512mib_resource_policy(self):
        text=(ROOT/"j46-profile.service").read_text()
        self.assertIn("LimitFSIZE=536870912",text)
        self.assertIn("RuntimeMaxSec=3300",text)
        self.assertIn("--no-block j46-recover.service",text)
        self.assertIn("TimeoutStartSec=1800",(ROOT/"j46-recover.service").read_text())


if __name__=="__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    files=[HERE/name for name in ("resource_preflight.py","bounded_log.py","window.py","fresh_process.py","test_resources.py")]
    files += [ROOT/"j46-profile.service",ROOT/"j46-recover.service"]
    (ROOT/"resource-validation.json").write_text(json.dumps(dict(passed=result.wasSuccessful(),tests=result.testsRun,
        errors=len(result.errors),failures=len(result.failures),torch_imported="torch" in sys.modules,
        actual_service_preflight_required=True,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
