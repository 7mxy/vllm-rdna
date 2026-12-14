"""Verify mapped kernel identities in the four owned workers (no GPU imports)."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027')
sys.path.insert(0, str(ROOT / 'final-qual-20261104'))
import provenance_candidate as original

tree = Path(os.environ['CAMPAIGN_TREE'])
original.EXPECTED = tree / 'vllm' / original.BASENAME
original.SHA256 = hashlib.sha256(original.EXPECTED.read_bytes()).hexdigest()
original.FLAGS = ('VLLM_DSV4_DETERMINISTIC_TOPK', 'VLLM_DSV4_CANONICAL_PREFILL_INDICES',
                  'VLLM_DSV4_CANONICAL_DECODE_INDICES')
if 'VLLM_DSV4_DSPARK_FULL_DRAFT' in os.environ:
    original.FLAGS += ('VLLM_DSV4_DSPARK_FULL_DRAFT',)
original.main()
out = Path(os.environ['ARM_OUT'])
(out / 'runtime-identity.json').write_text(json.dumps(dict(
    tree=str(tree), arm=os.environ['FAST_ARM'],
    extensions={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (tree / 'vllm').glob('*.so')},
    flags={k: v for k, v in os.environ.items() if k.startswith(('VLLM_', 'DENSE_', 'MHC_', 'DS_WIDTH'))}), indent=2))
