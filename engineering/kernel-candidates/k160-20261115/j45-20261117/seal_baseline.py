"""Read-only production inspection; write immutable copies only inside J45."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

WORK = Path(__file__).resolve().parent
KP = WORK.parent
sys.path.insert(0, str(KP / "release"))
sys.path.insert(0, str(KP))
import deploy_k160 as d
import driver_vram


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    snap = WORK / "sealed-j40"
    assert not snap.exists(), "Baseline already sealed; do not overwrite"
    for manifest in (d.ROOT / "MANIFEST.sha256", Path("/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256")):
        d.run(["sha256sum", "-c", str(manifest)])
    current = d.verify_deployment()
    state = d.service_state()
    assert state["ActiveState"] == "active" and current["lan_health"]
    assert not d.foreign_gpu_processes()
    d.idle()
    manifest_rows = [line.split(None, 1) for line in (d.ROOT / "MANIFEST.sha256").read_text().splitlines()]
    sources = {Path(name.strip()): digest for digest, name in manifest_rows}
    for name in ("MANIFEST.sha256", "RELEASE.json", "ROLLBACK-J36.json", "acceptance-cpu-tests.json"):
        sources[d.ROOT / name] = sha(d.ROOT / name)
    for path in d.DROPIN_LIVE.parent.glob("*.conf"):
        sources[path] = sha(path)
    for name in ("deployment.json", "accepted.json", "worker-startup.json", "worker-execution.json", "final-live-verification.json"):
        path = KP / "deploy-a44" / name
        sources[path] = sha(path)
    for name in ("audit.json", "FINAL-STATUS-20261117.json", "FINAL-EVIDENCE-A44.sha256"):
        sources[KP / name] = sha(KP / name)
    sealed_manifest = Path("/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256")
    sources[sealed_manifest] = sha(sealed_manifest)
    snap.mkdir()
    mapping = []
    for source, digest in sorted(sources.items()):
        assert sha(source) == digest
        dest = snap / "files" / str(source).lstrip("/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        assert sha(dest) == digest
        dest.chmod(0o444)
        mapping.append(dict(source=str(source), copy=str(dest.relative_to(snap)), sha256=digest))
    safe_prefixes = ("DSV4_", "VLLM_", "HIP_", "HSA_", "KP_A2A_", "CAMPAIGN_")
    safe_names = {"SPT_NOENV", "DS_WIDTH", "EAGER", "MHC_FIXED", "MTILE16", "DENSE_MTILE",
                  "OMP_NUM_THREADS", "GPU_MAX_HW_QUEUES", "PYTHONPATH", "LD_LIBRARY_PATH"}
    environments = {}
    for pid in current["phase_a"]["identities"]:
        env = {}
        for item in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"):
            if b"=" in item:
                key, value = (s.decode() for s in item.split(b"=", 1))
                if key in safe_names or key.startswith(safe_prefixes):
                    env[key] = value
        environments[pid] = env
    record = dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), service=state,
        live_verification=current, worker_environments=environments, sources=mapping,
        service_unit=d.run(["systemctl", "--user", "cat", "dsv4-c2"]).stdout,
        idle=True, foreign_gpu_processes=[], driver_vram=driver_vram.snapshot(),
        qwen=dict(provider="llm-2xmi50", model="qwen3.8-27b-hunter", base_url="http://gitea.invalid/v1",
                  configuration="/opt/deepseek-v41/host/.config/kilo/kilo.jsonc:71-85,333-355", authentication="No explicit credential in this provider's options; use configured Kilo integration"),
        constraints=dict(j40_read_only=True, j36_read_only=True, j45_promotion_requires_approval=True))
    (snap / "baseline.json").write_text(json.dumps(record, indent=2) + "\n")
    files = sorted(p for p in snap.rglob("*") if p.is_file())
    (snap / "MANIFEST.sha256").write_text("".join(f"{sha(p)}  {p.relative_to(snap)}\n" for p in files))
    for path in snap.rglob("*"):
        if path.is_file():
            path.chmod(0o444)
    for path in sorted((p for p in snap.rglob("*") if p.is_dir()), reverse=True):
        path.chmod(0o555)
    snap.chmod(0o555)
    print(json.dumps(dict(sealed=str(snap), source_files=len(mapping), workers=list(environments),
                         health=200, gpu_memory=record["driver_vram"]), indent=2))


if __name__ == "__main__":
    main()
