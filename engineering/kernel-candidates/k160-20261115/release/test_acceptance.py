"""CPU-only regression tests for phased production acceptance; no GPU imports."""
import copy
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import verify_workers as v
import deploy_k160 as d


def fixture():
    base = dict(captured_at=200., identities={}, workers={}, runtime={}, mtimes={})
    for rank in range(4):
        pid = str(100 + rank)
        base["identities"][pid] = dict(pid=int(pid), title=f"VLLM::Worker_TP{rank}_EP{rank}",
                                       start_ticks=1000, born=100.)
        base["workers"][pid] = dict(sha256=v.LIB_SHA, policy_sha256=v.POLICY_SHA,
            release_id=v.RELEASE, loader="vllm.general_plugins", runtime_flags=v.FLAGS.copy(),
            checked=18, mismatches=0, selected=10, counts={"128x512x4096": 10}, fallbacks=20)
        base["runtime"][pid] = dict(pid=int(pid), phase="after-capture", release_id=v.RELEASE,
            loader="vllm.general_plugins", runtime_flags=v.FLAGS.copy(), configuration=v.CONFIG.copy(),
            deterministic_algorithms=False)
        base["mtimes"][pid] = dict(worker=150., runtime=150.)
    after = copy.deepcopy(base)
    after["captured_at"] = 400.
    for pid in after["workers"]:
        after["workers"][pid]["counts"].update({key: 3 for key in v.M126})
        after["workers"][pid]["selected"] += 18
        after["mtimes"][pid]["worker"] = 350.
    workload = dict(started=250., finished=375., returncode=0, completed=True, timed_out=False)
    return base, after, workload


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.base, self.after, self.workload = fixture()
        self.keys = v.policy_keys()

    def execute(self):
        return v.validate(self.after, self.keys, self.base, self.workload)

    def test_startup_requires_no_m126(self):
        v.validate(self.base, self.keys)

    def test_fresh_six_shapes_four_workers(self):
        self.execute()

    def test_missing_worker(self):
        del self.after["workers"]["100"]
        with self.assertRaisesRegex(ValueError, "Missing worker"):
            self.execute()

    def test_missing_each_shape_on_each_worker(self):
        for pid in self.after["workers"]:
            for key in v.M126:
                bad = copy.deepcopy(self.after)
                bad["workers"][pid]["selected"] -= bad["workers"][pid]["counts"].pop(key)
                with self.subTest(pid=pid, shape=key), self.assertRaisesRegex(ValueError, "six M126"):
                    v.validate(bad, self.keys, self.base, self.workload)

    def test_stale_a40_a42_identity(self):
        self.after["runtime"]["100"]["pid"] = 1268365
        with self.assertRaisesRegex(ValueError, "Stale runtime PID"):
            self.execute()

    def test_proof_predates_current_process(self):
        self.after["mtimes"]["100"]["runtime"] = 99.
        with self.assertRaisesRegex(ValueError, "predates live worker"):
            self.execute()

    def test_wrong_library_or_policy(self):
        for key in ("sha256", "policy_sha256"):
            bad = copy.deepcopy(self.after)
            bad["workers"]["100"][key] = "bad"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "hash mismatch"):
                v.validate(bad, self.keys, self.base, self.workload)

    def test_nonzero_mismatch(self):
        self.after["workers"]["100"]["mismatches"] = 1
        with self.assertRaisesRegex(ValueError, "self-check failed"):
            self.execute()

    def test_proof_before_workload(self):
        self.after["mtimes"]["100"]["worker"] = 249.
        with self.assertRaisesRegex(ValueError, "predates required workload"):
            self.execute()

    def test_old_counts_not_new_execution(self):
        self.base["workers"]["100"]["counts"] = self.after["workers"]["100"]["counts"].copy()
        with self.assertRaisesRegex(ValueError, "six M126"):
            self.execute()

    def test_worker_replaced(self):
        self.after["identities"]["100"]["start_ticks"] += 1
        with self.assertRaisesRegex(ValueError, "Workers replaced"):
            self.execute()

    def test_bad_flags_or_fallback_selection(self):
        self.after["workers"]["100"]["runtime_flags"]["DSV4_HC_HEAD_DETERMINISTIC"] = "1"
        with self.assertRaisesRegex(ValueError, "flags"):
            self.execute()

    def test_unqualified_shape_rejected(self):
        self.after["workers"]["100"]["counts"]["512x512x4096"] = 1
        with self.assertRaisesRegex(ValueError, "fallback contract"):
            self.execute()

    def test_workload_failure_or_timeout(self):
        for update in (dict(returncode=1), dict(timed_out=True), dict(completed=False)):
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, "workload failed"):
                v.validate(self.after, self.keys, self.base, dict(self.workload, **update))

    def test_client_error_never_reaches_acceptance(self):
        for exc in (subprocess.CalledProcessError(1, ["fake"], output="failed"),
                    subprocess.TimeoutExpired(["fake"], 180)):
            with tempfile.TemporaryDirectory() as temp:
                with patch.object(d, "REPORT", Path(temp) / "deployment.json"), \
                     patch.object(d, "run", side_effect=exc), patch.object(v, "check") as gate:
                    with self.assertRaises(type(exc)):
                        d.activation(self.base)
                    gate.assert_not_called()
                    record = json.loads((Path(temp) / "activation-workload.json").read_text())
                    self.assertFalse(record["completed"])

    def test_snapshot_missing_or_extra_proof(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "stale worker proof"):
                v.snapshot(temp, self.base["identities"])

    def test_parser_roundtrip_and_reject_stale_extra_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for pid in self.base["identities"]:
                (root / f"k160-dense2d-worker-{pid}.json").write_text(json.dumps(self.base["workers"][pid]))
                (root / f"k160-runtime-{pid}-after-capture.json").write_text(json.dumps(self.base["runtime"][pid]))
            v.validate(v.snapshot(root, self.base["identities"]), self.keys)
            (root / "k160-dense2d-worker-1268365.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "stale worker proof"):
                v.snapshot(root, self.base["identities"])

    def test_old_healthy_service_is_not_new_restart(self):
        states = [dict(InvocationID="old", ActiveState="active", SubState="running"),
                  dict(InvocationID="new", ActiveState="active", SubState="running")]
        with patch.object(d, "service_state", side_effect=states), \
             patch.object(d, "health", return_value=True), patch.object(d.time, "sleep") as pause:
            self.assertEqual(d.wait_new_service("old")["InvocationID"], "new")
            pause.assert_called_once()

    def test_exact_a40_activation_workload_selected(self):
        args, protocol = d.activation_command(Path("/tmp/kilo/cpu-only-not-created"))
        self.assertEqual(Path(args[2]).name, "prefill_warmup.py")
        self.assertEqual(protocol["warmup_tokens"], 8192)
        self.assertEqual(protocol["seed_offset"], 1000003)
        self.assertEqual(protocol["a40_prompt_ids_sha256"],
                         "baafe933830d4c5fd17c7e28caccbe5e7f645d16778e159b10710d69d339b82a")
        self.assertNotIn("504", args)
        source = (d.KP / "prefill_warmup.py").read_text()
        self.assertIn('"for size in (8192,):"', source)
        self.assertIn('"random.Random(20261115 + size + 1000003)"', source)

    def test_reject_changed_a40_workload_source(self):
        with patch.object(d, "sha", return_value="bad"):
            with self.assertRaisesRegex(RuntimeError, "workload source changed"):
                d.activation_command(Path("/tmp/kilo/not-created"))

    def test_actual_dspark_budget_and_actual_dense_chunker(self):
        runtime = Path("/opt/deepseek-v41/model-storage/dsv4-j35-runtime/vllm")
        spec_tree = ast.parse((runtime / "config/speculative.py").read_text())
        method = copy.deepcopy(next(n for n in ast.walk(spec_tree)
            if isinstance(n, ast.FunctionDef) and n.name == "max_num_new_slots_for_drafting"))
        method.decorator_list = []
        namespace = {}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                     "actual-speculative-property", "exec"), namespace)
        fake_spec = types.SimpleNamespace(num_speculative_tokens=3, use_dflash=lambda: False,
                                          parallel_drafting=True, uses_draft_model=lambda: False)
        slots = namespace[method.name](fake_spec)
        self.assertEqual(slots, 2)
        scheduler = ast.parse((runtime / "v1/core/sched/scheduler.py").read_text())
        expression = next(n.value for n in ast.walk(scheduler) if isinstance(n, ast.Assign)
            and ast.unparse(n.value) == "min(num_new_tokens, token_budget, input_budget - draft_slots)")
        expression = compile(ast.Expression(expression), "actual-scheduler-budget", "eval")
        scheduled = {length: eval(expression, {}, dict(num_new_tokens=length, token_budget=512,
                                                     input_budget=512, draft_slots=slots))
                     for length in (504, 8192)}
        self.assertEqual(scheduled, {504: 504, 8192: 510})

        chunk_path = Path("/opt/deepseek-v41/kernels/prod-j34/kp_dense_chunk.py")
        spec = importlib.util.spec_from_file_location("cpu_dense_chunk_test", chunk_path)
        chunk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(chunk)
        bf16 = object()
        class Tensor:
            def __init__(self, rows, cols=4):
                self.shape, self.dtype = (rows, cols), bf16
            def view(self, *args):
                return self
            def __getitem__(self, item):
                start, stop, step = item.indices(self.shape[0])
                return Tensor(len(range(start, stop, step)))
        seen = []
        class Linear:
            def apply_weights(self, layer, x, bias=None, **kwargs):
                seen.append(x.shape[0])
                return x
        fake_torch = types.SimpleNamespace(bfloat16=bf16,
            cuda=types.SimpleNamespace(is_current_stream_capturing=lambda: False),
            cat=lambda rows: Tensor(sum(t.shape[0] for t in rows)))
        module = types.SimpleNamespace(Fp8BlockScaledMMLinearKernel=Linear,
                                       _use_bf16_fast_path=lambda layer: True)
        with patch.dict(sys.modules, {"torch": fake_torch}), \
             patch.dict(d.os.environ, {"DSV4_KP_DENSE_CHUNK_ROWS": "128"}):
            chunk.patch(module)
            layer = types.SimpleNamespace(_dsv4_bf16_fast_scales_kn=True)
            for prompt, expected in ((504, [128, 128, 128, 120]), (8192, [128, 128, 128, 126])):
                seen.clear()
                Linear().apply_weights(layer, Tensor(scheduled[prompt]))
                self.assertEqual(seen, expected)
            fake_torch.cuda.is_current_stream_capturing = lambda: True
            seen.clear()
            Linear().apply_weights(layer, Tensor(510))
            self.assertEqual(seen, [510], "Capture must not be mistaken for eager row-chunk execution")


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(AcceptanceTests))
    report = dict(passed=result.wasSuccessful(), tests=result.testsRun,
                  failures=len(result.failures), errors=len(result.errors),
                  source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (Path(__file__), Path(v.__file__), Path(d.__file__))})
    paths = [d.KP / "prefill_warmup.py", d.KP / "prefill_baseline.py",
             Path("/opt/deepseek-v41/kernels/prod-j34/kp_dense_chunk.py"),
             Path("/opt/deepseek-v41/model-storage/dsv4-j35-runtime/vllm/config/speculative.py"),
             Path("/opt/deepseek-v41/model-storage/dsv4-j35-runtime/vllm/v1/core/sched/scheduler.py")]
    report["execution_path_source_sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (Path(__file__).parent / "acceptance-cpu-tests.json").write_text(json.dumps(report, indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
