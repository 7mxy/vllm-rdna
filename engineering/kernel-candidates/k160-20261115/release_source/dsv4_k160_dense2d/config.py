"""Immutable package assets and explicit configuration; no benchmark dependency."""
import hashlib
import json
import os
from pathlib import Path

PACKAGE=Path(__file__).resolve().parent
LIB_SHA="0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418"
POLICY_SHA="3fdf7cc14415bd6b7c95b620f82d0142c010782e756730118603e128c24f5ba6"
RELEASE_ID="k160-dense2d-0.1.0rc1"
FLAGS=("DSV4_K160_DENSE2D","DSV4_KP_MM_REGISTER","DSV4_KP_DENSE_2D","DSV4_HC_HEAD_DETERMINISTIC",
       "DSV4_KP_POST_CAPTURE_EMPTY_CACHE","DSV4_KP_PROFILE16","DSV4_KP_LEDGER16","DSV4_KP_CENSUS16","DSV4_LP_OBSERVER","SPT_NOENV")


def verify_assets():
    library=PACKAGE/"assets/kp_dense_2d.so"
    policy_path=PACKAGE/"assets/policy.json"
    if hashlib.sha256(library.read_bytes()).hexdigest()!=LIB_SHA:
        raise RuntimeError("K160 production extension kernel seal mismatch")
    policy_bytes=policy_path.read_bytes()
    sha=hashlib.sha256(policy_bytes).hexdigest()
    if sha!=POLICY_SHA:
        raise RuntimeError("K160 production extension policy seal mismatch")
    policy=json.loads(policy_bytes)
    if policy["library_sha256"]!=LIB_SHA or len(policy["selected"])!=24:
        raise RuntimeError("K160 production extension policy identity mismatch")
    return library,policy,sha


def proof_directory():
    value=os.environ.get("DSV4_K160_PROOF_DIR") or os.environ.get("ARM_OUT")
    if not value:
        raise RuntimeError("Enabled K160 extension requires an explicit worker-proof directory")
    directory=Path(value)
    directory.mkdir(parents=True,exist_ok=True)
    return directory


def live_flags():
    return {name:os.environ.get(name) for name in FLAGS}
