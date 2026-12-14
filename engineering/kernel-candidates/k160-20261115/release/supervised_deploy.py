"""Run under systemd; ExecStopPost independently restores J36 unless accepted."""
import json
import os
from pathlib import Path
import shutil
import sys
import time

import deploy_k160 as d

ATTEMPT = d.KP / os.environ.get("K160_DEPLOY_ATTEMPT", "deploy-a44")
SUCCESS = ATTEMPT / "accepted.json"


def current_j36():
    if d.DROPIN_LIVE.exists() or not d.health(d.LOCAL) or not d.health(d.LAN):
        return False
    if d.service_state().get("ActiveState") != "active":
        return False
    main = d.run(["systemctl", "--user", "show", "dsv4-c2", "-p", "MainPID", "--value"]).stdout.strip()
    if "serve_c2_j36_register.sh" not in Path(f"/proc/{main}/cmdline").read_bytes().decode():
        return False
    live = d.workers.identities()
    for pid in live:
        env = dict(item.split(b"=", 1) for item in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0") if b"=" in item)
        if env.get(b"DSV4_K160_DENSE2D") == b"1" or env.get(b"DSV4_KP_MM_REGISTER") != b"1":
            return False
    info = d.model_info()
    return info["id"] == "dsv4-flash" and info["max_model_len"] == 204800


def recover():
    ATTEMPT.mkdir(exist_ok=True)
    if SUCCESS.exists():
        print("ACCEPTED_NO_ROLLBACK", flush=True)
        return
    try:
        healthy_j36 = current_j36()
    except (OSError, ValueError):
        healthy_j36 = False
    if healthy_j36:
        result = dict(health=True, retained_j36=True, unnecessary_restart_avoided=True)
    else:
        result = d.rollback()
        if not result["health"] or not d.health(d.LAN):
            raise RuntimeError("J36 recovery health failed")
    (ATTEMPT / "recovery.json").write_text(json.dumps(result, indent=2))
    print("J36_RECOVERY " + json.dumps(result), flush=True)


def main():
    if sys.argv[1] == "recover":
        recover()
        return
    if sys.argv[1] == "check":
        assert not SUCCESS.exists(), "Attempt already accepted"
        assert current_j36(), "Healthy J36 required before deployment"
        assert not d.foreign_gpu_processes(), "Foreign GPU owner"
        d.idle()
        d.activation_command(ATTEMPT)
        d.run(["sha256sum", "-c", str(d.ROOT / "MANIFEST.sha256")])
        d.run(["sha256sum", "-c", "/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256"])
        assert json.loads((d.KP / "audit.json").read_text())["passed"]
        print("SUPERVISOR_PREFLIGHT_OK", flush=True)
        return
    ATTEMPT.mkdir(exist_ok=False)
    if d.REPORT.exists():
        (ATTEMPT / "previous-deploy-report.json").write_bytes(d.REPORT.read_bytes())
    if d.PROOF_DIR.exists():
        shutil.copytree(d.PROOF_DIR, ATTEMPT / "previous-worker-proofs")
    rollback_record = d.ROOT / "ROLLBACK-J36.json"
    if rollback_record.exists():
        shutil.copyfile(rollback_record, ATTEMPT / "previous-rollback-record.json")
    d.REPORT = ATTEMPT / "deployment.json"
    d.main()
    result = json.loads(d.REPORT.read_text())
    assert result["deployed"] and result["post_wait_health"]
    assert result["rollback_readiness"]["passed"]
    SUCCESS.write_text(json.dumps(dict(accepted_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                      report=str(d.REPORT)), indent=2))


if __name__ == "__main__":
    main()
