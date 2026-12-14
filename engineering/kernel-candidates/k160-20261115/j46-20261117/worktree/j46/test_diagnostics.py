"""CPU-only: no torch import, model request, service mutation or GPU context."""
import copy
import ast
import datetime
import hashlib
import importlib.metadata
import json
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "runtime-site"))
import j46_diagnostics
from j46_diagnostics.core import coverage, union_ms
from j46_diagnostics.observer import Observer
import window
from request_case import compare


def segment(start=0, count=4, **updates):
    value = dict(row_start=start, count=count, sequence_start=0, block_size=4,
        block_table=[0,1], physical_blocks=2, block_stride=4096, cache_base=2**34,
        table_base=2**36, table_request_offset=0, output_row_bytes=1024)
    value.update(updates)
    return value


class Tests(unittest.TestCase):
    def stats(self, values, ptr, segments=None, capacity=12, **kwargs):
        return coverage(values, ptr, capacity_rows=capacity,
                        segments=[segment()] if segments is None else segments, **kwargs)

    def test_complete_prefix_ignores_only_unused_capacity(self):
        result, refs, raw = self.stats([3,1,3,0,999999], [0,2,4])
        self.assertEqual(result["total_consumed_CSR_entries"],4)
        self.assertEqual(result["unique_logical_KV_rows"],3)
        self.assertEqual(result["duplicate_valid_references"],1)
        self.assertEqual(result["unused_capacity_entries"],1)
        self.assertEqual(len(raw),16)
        self.assertIsNone(result["measured_DRAM_bytes"])
        self.assertEqual(result["gather_source_requested_bytes"],4*587)

    def test_input_order_and_membership_never_modified(self):
        values, ptr = [3,0,3,2,-1,123456], [0,2,5]
        before = copy.deepcopy((values,ptr))
        self.stats(values,ptr)
        self.assertEqual((values,ptr),before)
        self.assertNotEqual(self.stats([0,3,3],[0,3])[0]["ordered_consumed_prefix_sha256"],
                            self.stats([3,0,3],[0,3])[0]["ordered_consumed_prefix_sha256"])

    def test_zero_denominators(self):
        row, _, _ = self.stats([], [0], segments=[])
        self.assertIsNone(row["coverage"])
        self.assertIsNone(row["duplication"])

    def test_masked_slots_not_duplicate_references(self):
        row, _, _ = self.stats([-1,2,2,-1],[0,4])
        self.assertEqual(row["duplicate_valid_references"],1)
        self.assertEqual(row["masked_sentinel_entries"],2)
        self.assertEqual(row["duplication"],4)
        self.assertEqual(row["valid_duplication"],2)

    def test_bad_row_pointers(self):
        for ptr in ([1,2], [0,3,2], [0,-1], [0,5], [0,1.5]):
            with self.subTest(ptr=ptr), self.assertRaises(ValueError):
                self.stats([0,1,2,3],ptr)

    def test_no_truncation_on_copy_budget(self):
        with self.assertRaisesRegex(ValueError,"budget"):
            self.stats([0,1,2],[0,3],max_entries=2)

    def test_invalid_active_index(self):
        for value in (-2,12,2**31):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError,"index"):
                self.stats([value],[0,1])

    def test_two_compressed_swa_gathers_disjoint(self):
        # compressed current length4, SWA starts at reserved n_compressed8;
        # [4,8) is workspace capacity, NOT an eligible materialized interval.
        both = [segment(),segment(8,4,cache_base=2**35)]
        row, _, _ = self.stats([0,3,8,11],[0,4],segments=both)
        self.assertEqual(row["eligible_KV_rows"],8)
        self.assertEqual(row["coverage"],0.5)

    def test_gap_is_not_silently_masked_or_eligible(self):
        with self.assertRaisesRegex(ValueError,"not materialized"):
            self.stats([5],[0,1],segments=[segment(),segment(8,4)])

    def test_gather_already_compressed_no_second_division(self):
        row, _, _ = self.stats([0,3],[0,2],segments=[segment(count=4)])
        self.assertEqual(row["materialized_KV_rows"],4)

    def test_physical_prefix_alias_is_distinct_from_logical_rows(self):
        row, _, _ = self.stats([0,8],[0,1,2],segments=[segment(),segment(8,4)])
        self.assertEqual(row["unique_logical_KV_rows"],2)
        self.assertEqual(row["unique_physical_referenced_rows"],1)
        self.assertEqual(row["unique_physical_materialized_rows"],4)

    def test_physical_bounds(self):
        with self.assertRaisesRegex(ValueError,"Physical block"):
            self.stats([0],[0,1],segments=[segment(block_table=[99])])

    def test_overlapping_materialization_rejected(self):
        with self.assertRaisesRegex(ValueError,"Overlapping"):
            self.stats([0],[0,1],segments=[segment(),segment(2,4)])

    def test_adjacent_blocks_reuse_physical_identity_not_swa_slot(self):
        first, previous, _ = self.stats([0,1],[0,2])
        self.assertIsNone(first["adjacent_reuse_fraction"])
        second, _, _ = self.stats([1,2],[0,2],previous_physical=previous)
        self.assertEqual(second["adjacent_reuse_fraction"],0.5)
        shifted, _, _ = self.stats([0],[0,1],segments=[segment(sequence_start=4)],previous_physical=previous)
        self.assertEqual(shifted["adjacent_reuse_fraction"],0)

    def test_large_physical_addresses_not_int32_truncated(self):
        _, refs, _ = self.stats([0],[0,1])
        self.assertGreater(next(iter(refs))[0],2**31)

    def test_interval_union_never_adds_nested_stages(self):
        self.assertEqual(union_ms([(0.,10.),(2.,4.),(3.,7.),(12.,13.)]),11.)
        self.assertEqual(union_ms([]),0)
        for bad in ([(-1,1)],[(2,1)],[(0,float("nan"))]):
            with self.assertRaises(ValueError):
                union_ms(bad)

    def fake_observer(self, capture=False):
        trace = []
        class Event:
            def record(self, stream): trace.append("record")
            def synchronize(self): raise AssertionError("No sync inside timed original")
        cuda = types.SimpleNamespace(Event=lambda **kwargs:Event(),
            current_stream=lambda:types.SimpleNamespace(cuda_stream=7),
            is_current_stream_capturing=lambda:capture)
        observer = Observer(types.SimpleNamespace(cuda=cuda),"/tmp/kilo")
        observer.control = {}
        return observer, trace

    def test_original_once_same_args_and_return_identity(self):
        obs, trace = self.fake_observer()
        value = object()
        def original(arg, **kwargs):
            trace.append("original")
            self.assertIs(arg,value)
            self.assertEqual(kwargs,{"unchanged":True})
            return value
        self.assertIs(obs.timed("x",original,(value,),{"unchanged":True}),value)
        self.assertEqual(trace,["record","original","record"])

    def test_nested_events_do_not_create_distinct_streams(self):
        obs, trace = self.fake_observer()
        obs.timed("outer",lambda:obs.timed("inner",lambda:None,(),{}),(),{})
        self.assertEqual({row["stream"] for row in obs.events},{7})
        self.assertEqual(obs.pair_count,2)

    def test_graph_capture_bypass(self):
        obs, trace = self.fake_observer(capture=True)
        self.assertEqual(obs.timed("x",lambda:42,(),{}),42)
        self.assertEqual(trace,[])
        self.assertEqual(obs.events,[])

    def test_budget_fail_closed_not_partial_success(self):
        obs, trace = self.fake_observer()
        obs.pair_count = 384
        self.assertEqual(obs.timed("x",lambda:42,(),{}),42)
        self.assertIsNone(obs.control)
        self.assertEqual(obs.events,[])
        self.assertEqual(obs.diagnostic_failure['failure_class'],'diagnostic_event_budget')

    def test_plugin_optin_default_noop_no_torch_import(self):
        with patch.dict(j46_diagnostics.os.environ,{"J46_DIAGNOSTICS":"0"}):
            j46_diagnostics.register()
        self.assertNotIn("torch",sys.modules)

    def test_native_entrypoint_discovery_cpu_only(self):
        distributions = list(importlib.metadata.distributions(path=[str(HERE / "runtime-site")]))
        points = [ep for dist in distributions for ep in dist.entry_points]
        self.assertTrue(any(ep.group == "vllm.general_plugins" and ep.value == "j46_diagnostics:register" for ep in points))

    def test_import_finder_reentry_with_existing_hook(self):
        from j46_diagnostics import observer
        class Loader:
            def create_module(self,spec): return None
            def exec_module(self,module): pass
        class ExistingFinder:
            def find_spec(self,fullname,path=None,target=None):
                for finder in sys.meta_path:
                    if finder is not self:
                        result = finder.find_spec(fullname,path,target)
                        if result is not None:
                            return result
                return importlib.machinery.ModuleSpec(fullname,Loader())
        previous = sys.meta_path
        with tempfile.TemporaryDirectory(dir=HERE.parent) as temp, \
             patch.dict(j46_diagnostics.os.environ,{"J46_DIAGNOSTICS":"1","J46_EVIDENCE_DIR":temp}), \
             patch.dict(j46_diagnostics.TARGETS,{"j46_cpu_fake":"install_attention"},clear=True), \
             patch.object(j46_diagnostics,"_registered",False), \
             patch.object(observer,"install_attention") as install:
            try:
                sys.meta_path = [ExistingFinder()]
                j46_diagnostics.register()
                spec = sys.meta_path[0].find_spec("j46_cpu_fake")
                module = types.SimpleNamespace(__file__=str(HERE / "runtime/vllm/cpu_fake.py"))
                spec.loader.exec_module(module)
                install.assert_called_once_with(module)
            finally:
                sys.meta_path = previous
        self.assertNotIn("torch",sys.modules)

    def test_prepared_runtime_command_preserves_numerical_configuration(self):
        from launcher_environment17 import environment_command
        command = json.loads((HERE / "runtime-command.json").read_text())
        original, argv = environment_command((ROOT.parent / "release/serve_c2_k160_dense2d.sh").read_text())
        expected = [token.replace("$PORT","18321") for token in argv[:-2]]
        self.assertEqual(command["argv"],expected)
        allowed = {"PYTHONPATH","DSV4_K160_PROOF_DIR","KP_A2A_KEY","PORT","ARM_OUT","DSV4_CORRECTNESS_PROOF_DIR",
                   "TMPDIR","TRITON_CACHE_DIR","VLLM_CACHE_ROOT","XDG_CACHE_HOME","TORCH_EXTENSIONS_DIR"}
        for key,value in (item.split("=",1) for item in original):
            if key not in allowed:
                self.assertEqual(command["env"][key],value,key)
        self.assertEqual(command["env"]["PORT"],"18321")
        self.assertEqual(command["env"]["PYTHONPATH"].split(":")[:2],
                         [str(HERE / "runtime-site"),str(HERE / "runtime")])
        self.assertTrue(str(HERE) in command["env"]["DSV4_K160_PROOF_DIR"])

    def test_actual_inherited_indexer_boundary_resolves(self):
        package = HERE / "runtime/vllm/models/deepseek_v4"
        definitions = {}
        for path in (package/"attention.py",package/"amd/rocm.py",package/"amd/rdna/attention.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node,ast.ClassDef):
                    definitions[node.name] = ([ast.unparse(base) for base in node.bases],
                        {method.name for method in node.body if isinstance(method,ast.FunctionDef)})
        def owner(name, method):
            bases, methods = definitions[name]
            if method in methods:
                return name
            return next((found for base in bases if base in definitions
                         for found in [owner(base,method)] if found),None)
        self.assertEqual(owner("DeepseekV4RDNAAttention","_sparse_indexer_and_attn"),"DeepseekV4Attention")

    def test_no_authorization_means_no_stop_or_attempt(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(window.d,"run") as commands:
            with self.assertRaises(PermissionError):
                window.run(Path(temp)/"absent.json")
            commands.assert_not_called()

    def test_authorization_expiry_scope_and_recovery_budget(self):
        now = datetime.datetime.now(datetime.timezone.utc)
        valid = dict(authorised_by_user=True, scope="J46_DIAGNOSTIC_ONLY", user_instruction_reference="CPU TEST ONLY",
                     window_start_utc=(now-datetime.timedelta(seconds=1)).isoformat(),
                     window_end_utc=(now+datetime.timedelta(seconds=5200)).isoformat())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"auth.json"
            path.write_text(json.dumps(valid))
            self.assertEqual(window.authorise(path,now)["scope"],"J46_DIAGNOSTIC_ONLY")
            for change in (dict(authorised_by_user=False),dict(scope="OTHER"),
                           dict(window_end_utc=(now+datetime.timedelta(seconds=100)).isoformat())):
                path.write_text(json.dumps(dict(valid,**change)))
                with self.assertRaises(PermissionError):
                    window.authorise(path,now)

    def test_unarmed_recovery_no_service_operation(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(window,"ATTEMPT",Path(temp)), patch.object(window.d,"run") as commands:
            window.recover()
            commands.assert_not_called()

    def test_unsupervised_controller_rejected(self):
        def response(args, **kwargs):
            name = args[3]
            return types.SimpleNamespace(stdout=f"LoadState=loaded\nFragmentPath={ROOT/name}\nDropInPaths=\nMainPID=0\nActiveState=active\n")
        with patch.object(window.d,"run",side_effect=response):
            with self.assertRaisesRegex(RuntimeError,"unsupervised"):
                window.require_supervision()

    def test_supervisor_overrides_rejected(self):
        with patch.object(window.d,"run",return_value=types.SimpleNamespace(stdout="LoadState=loaded\nDropInPaths=foreign.conf\n")):
            with self.assertRaisesRegex(RuntimeError,"overrides"):
                window.require_supervision()

    def test_numerical_comparison_does_not_relax(self):
        row = dict(prompt_ids_sha256="a", token_ids=[1], logprob_bits=["3f800000"],text="x",cache_salt="fixture")
        self.assertTrue(compare(row,row)["strict_exact"])
        for key in row:
            bad = dict(row)
            bad[key] = "changed"
            with self.assertRaises(RuntimeError):
                compare(row,bad)

    def test_unsupported_cache_reset_is_rejected_before_network(self):
        import request_case
        with patch.object(request_case.urllib.request,"urlopen") as network:
            with self.assertRaisesRegex(ValueError,"Unsupported"):
                request_case.post("/reset_prefix_cache")
            network.assert_not_called()

    def test_recovery_separate_pinned_unit(self):
        profile = (ROOT / "j46-profile.service").read_text()
        recover = (ROOT / "j46-recover.service").read_text()
        self.assertIn("RuntimeMaxSec=3300",profile)
        self.assertIn("TimeoutStopSec=90",profile)
        self.assertIn("LimitFSIZE=536870912",profile)
        self.assertIn("ExecStopPost=/usr/bin/systemctl --user start --no-block j46-recover.service",profile)
        self.assertIn(str(HERE / "window.py")+" recover",recover)
        self.assertIn("TimeoutStartSec=1800",recover)


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    sources = sorted(p for p in HERE.rglob("*.py") if "runtime" not in p.relative_to(HERE).parts and "__pycache__" not in p.parts)
    report = dict(status="CPU_TESTED_ONLY", tests=result.testsRun, passed=result.wasSuccessful(),
                  failures=len(result.failures), errors=len(result.errors), torch_imported="torch" in sys.modules,
                  source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  gpu_measurement_authorised=False, gpu_tests_run=False)
    (ROOT / "instrumentation-validation.json").write_text(json.dumps(report,indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
