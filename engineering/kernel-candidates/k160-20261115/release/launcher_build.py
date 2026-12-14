"""Deterministic launcher derivation for the K160 dense2D release; CPU-only."""
import hashlib
from pathlib import Path

from launcher_environment17 import prepare_launcher_environment

PLUGIN_ENV = ("DSV4_K160_DENSE2D", "DSV4_K160_PROOF_DIR")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def build(sealed, site=None, proof_dir=None, cache_root=None, out=None, a2a_key=None):
    """Return (launcher_text, environment_proof). Only intended assignments change."""
    text = sealed
    if cache_root is not None:
        old = "P=/opt/deepseek-v41/build-history/rocm10/phase-c2/j16-prod"
        if text.count(old) != 1:
            raise RuntimeError("P anchor not unique")
        text = text.replace(old, "P=" + str(cache_root))
    if a2a_key is not None:
        old = "KP_A2A_KEY=c2-j36-register"
        if text.count(old) != 1:
            raise RuntimeError("KP_A2A_KEY anchor not unique")
        text = text.replace(old, "KP_A2A_KEY=" + str(a2a_key))
    if out is not None:
        old = 'ARM_OUT="$BOOT"'
        if text.count(old) != 1:
            raise RuntimeError("ARM_OUT anchor not unique")
        text = text.replace(old, "ARM_OUT=" + str(out))
    if site is not None or proof_dir is not None:
        anchor = "DSV4_KP_MM_REGISTER=1 PYTHONPATH="
        if text.count(anchor) != 1:
            raise RuntimeError("PYTHONPATH anchor not unique")
        additions = ["DSV4_KP_MM_REGISTER=1"]
        if site is not None:
            additions.append("DSV4_K160_DENSE2D=1")
        if proof_dir is not None:
            additions.append("DSV4_K160_PROOF_DIR=" + str(proof_dir))
        prefix = (str(site) + ":") if site is not None else ""
        text = text.replace(anchor, " ".join(additions) + " PYTHONPATH=" + prefix)
    text, env = prepare_launcher_environment(text)
    return text, env


def diff_summary(before, after):
    import difflib
    return "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                        "sealed", "derived"))
