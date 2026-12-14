"""Prepare an isolated Ref50 launcher; never edit the validated implementation."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maxbat", type=int, choices=(512, 1024, 2048), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiler-dir", type=Path)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--kv-bytes", type=int, choices=(3000000000, 4000000000), default=4000000000)
    draft = parser.add_mutually_exclusive_group()
    draft.add_argument("--mtp-tokens", type=int, choices=(1,))
    draft.add_argument("--dspark", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    tree = Path("/opt/deepseek-v41/archive/framework-src/vllm-rdna-v031")
    control = Path(
        "/opt/deepseek-v41/host/w4a8_runs/dsv4-k160-bf16-trace/"
        "ref50-long-repeats-20261020T114238Z"
    )
    source = control / "serve_ref50_ab.sh"
    banked = root / "ref50-validation-followup/scripts/serve-reference0-prefixoff.sh"
    original = source.read_bytes()
    if original != banked.read_bytes():
        raise SystemExit("Control launcher differs from banked reference")
    expected = "112f1a03c63a459694418d2251d85554b91300680d35cdab7a4b9cee04801041"
    extension = tree / "vllm/_rocm_C.abi3.so"
    if hashlib.sha256(extension.read_bytes()).hexdigest() != expected:
        raise SystemExit("Ref50 extension mismatch")
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=tree, text=True
    ).strip()
    diff_sha = hashlib.sha256(
        subprocess.check_output(["git", "diff", "--binary"], cwd=tree)
    ).hexdigest()
    if head != "d33756ce378b7da27708feae75c207fdb28755c0":
        raise SystemExit("Ref50 source HEAD mismatch")
    if diff_sha != "81c04d81ef9b2ec280bcf547240e66ca21548e6ec2f16d51b05ac8f33bf6062e":
        raise SystemExit("Ref50 tracked source diff mismatch")
    extra_sources = [
        "vllm/models/deepseek_v4/amd/rdna/ref50_probe.py",
        "tools/rdna/port_v031/collective_probe.py",
        "tools/rdna/port_v031/dsv4_ref_fp16_cosine.py",
        "tools/rdna/port_v031/dsv4_single_token_reference.py",
    ]
    extra_digests = {
        name: hashlib.sha256((tree / name).read_bytes()).hexdigest()
        for name in extra_sources
    }
    text = original.decode()
    if text.count("MAXBAT=512") != 1:
        raise SystemExit("Expected exactly one control batch setting")
    if text.count("KV=4000000000") != 1:
        raise SystemExit("Expected exactly one control KV budget")
    text = text.replace("KV=4000000000", f"KV={args.kv_bytes}")
    profiler_config = None
    extra_args = []
    if args.enforce_eager:
        extra_args.append("--enforce-eager")
    if args.profiler_dir is not None:
        if not args.profiler_dir.is_absolute() or any(c.isspace() for c in str(args.profiler_dir)):
            raise SystemExit("Profiler directory must be absolute without whitespace")
        profiler_config = {
            "profiler": "torch", "torch_profiler_dir": str(args.profiler_dir),
            "max_iterations": 8, "ignore_frontend": True,
            "torch_profiler_with_stack": False, "torch_profiler_use_gzip": True,
        }
        config = json.dumps(profiler_config, separators=(",", ":")).replace('"', '\\"')
        extra_args.append("--profiler-config " + config)
    speculative_config = None
    if args.mtp_tokens is not None:
        speculative_config = {"method": "mtp", "num_speculative_tokens": args.mtp_tokens}
    elif args.dspark:
        # Supply the checkpoint block size explicitly: this tree's earlier
        # validator rejects the omitted count before its DSpark default runs.
        speculative_config = {"method": "dspark", "num_speculative_tokens": 5}
    if speculative_config is not None:
        config = json.dumps(speculative_config, separators=(",", ":")).replace('"', '\\"')
        extra_args.append("--speculative-config " + config)
    if extra_args:
        needle = 'EXTRA_ARGS="--kv-cache-dtype fp8 --no-enable-prefix-caching"'
        if text.count(needle) != 1:
            raise SystemExit("Expected exactly one EXTRA_ARGS assignment")
        text = text.replace(needle, needle[:-1] + ' ' + ' '.join(extra_args) + '"')
    # Record every requested configuration change in a fresh run directory.
    args.output.mkdir(parents=False, exist_ok=False)
    launcher = args.output / "serve.sh"
    launcher.write_text(text.replace("MAXBAT=512", f"MAXBAT={args.maxbat}"))
    shutil.copytree(control / "probe", args.output / "probe", ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    provenance = {
        "control_launcher": str(source),
        "control_launcher_sha256": hashlib.sha256(original).hexdigest(),
        "experiment_launcher_sha256": hashlib.sha256(launcher.read_bytes()).hexdigest(),
        "max_num_batched_tokens": args.maxbat,
        "kv_cache_memory_bytes": args.kv_bytes,
        "enforce_eager": args.enforce_eager,
        "profiler_config": profiler_config,
        "speculative_config": speculative_config,
        "extension_sha256": expected,
        "source_head": head,
        "source_diff_sha256": diff_sha,
        "untracked_source_sha256": extra_digests,
        "source_status": subprocess.check_output(["git", "status", "--short"], cwd=tree, text=True),
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(launcher)


if __name__ == "__main__":
    main()
