#!/usr/bin/env bash
set -euo pipefail

image="${ATOM_IMAGE:-rocm/atom:latest}"
pull="${PULL_ATOM_IMAGE:-0}"
min_free_gb="${MIN_ROOT_FREE_GB:-90}"

free_gb() {
  df -BG / | awk 'NR == 2 { gsub("G", "", $4); print $4 }'
}

if ! docker image inspect "$image" >/dev/null 2>&1; then
  if [[ "$pull" != "1" ]]; then
    echo "Image not local: $image" >&2
    echo "Set PULL_ATOM_IMAGE=1 to pull it after checking root disk headroom." >&2
    exit 2
  fi

  free="$(free_gb)"
  if (( free < min_free_gb )); then
    echo "Refusing to pull $image with only ${free}G free on /; need at least ${min_free_gb}G." >&2
    exit 3
  fi

  docker pull "$image"
fi

docker run --rm -i \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --ipc=host \
  -e HSA_OVERRIDE_GFX_VERSION=10.3.0 \
  -e AITER_GFX1030_ALLOWLIST_PATCH="${AITER_GFX1030_ALLOWLIST_PATCH:-0}" \
  -e AITER_GFX1030_MHA_CONFIG_FROM="${AITER_GFX1030_MHA_CONFIG_FROM:-}" \
  -e AITER_RUN_TINY_OP="${AITER_RUN_TINY_OP:-0}" \
  -e AITER_RUN_EXTENDED_OPS="${AITER_RUN_EXTENDED_OPS:-0}" \
  -e AITER_EXTENDED_PROBES="${AITER_EXTENDED_PROBES:-silu,rms,rope}" \
  -e AITER_RUN_ATTENTION_PROBE="${AITER_RUN_ATTENTION_PROBE:-0}" \
  -e AITER_RUN_PAGED_ATTENTION_PROBE="${AITER_RUN_PAGED_ATTENTION_PROBE:-0}" \
  -e ENABLE_CK="${AITER_ENABLE_CK:-1}" \
  -e AITER_LOG_LEVEL=WARNING \
  "$image" \
  python3 - <<'PY'
import importlib
import os
from pathlib import Path
import sys
import traceback

def replace_once(path, old, new):
    text = path.read_text()
    if new in text:
        return
    if old not in text:
        raise RuntimeError(f"pattern not found in {path}: {old!r}")
    path.write_text(text.replace(old, new, 1))

def maybe_apply_gfx1030_allowlist_patch():
    if os.getenv("AITER_GFX1030_ALLOWLIST_PATCH") != "1":
        return

    build_targets = Path("/app/aiter-test/aiter/jit/utils/build_targets.py")
    replace_once(
        build_targets,
        '    18: "gfx1250",\n}',
        '    18: "gfx1250",\n    19: "gfx1030",\n}',
    )
    replace_once(
        build_targets,
        '    "gfx950": 256,  # MI350\n}',
        '    "gfx950": 256,  # MI350\n    "gfx1030": 72,  # Radeon Pro V620 / Navi 21\n}',
    )

    core = Path("/app/aiter-test/aiter/jit/core.py")
    replace_once(
        core,
        '        "gfx1100",\n',
        '        "gfx1030",\n        "gfx1100",\n',
    )

    cpp_utils = Path("/app/aiter-test/csrc/cpp_itfs/utils.py")
    replace_once(
        cpp_utils,
        '        "gfx950",\n    ]',
        '        "gfx950",\n        "gfx1030",\n    ]',
    )

    source_arch = os.getenv("AITER_GFX1030_MHA_CONFIG_FROM")
    if source_arch:
        config_dir = Path("/app/aiter-test/aiter/ops/triton/configs")
        src = config_dir / f"{source_arch}-MHA-DEFAULT.json"
        dst = config_dir / "gfx1030-MHA-DEFAULT.json"
        if not src.exists():
            raise RuntimeError(f"source MHA config not found: {src}")
        dst.write_text(src.read_text())
        print(f"gfx1030_mha_config: copied from {source_arch}")

    print("gfx1030_allowlist_patch: applied")

def load(name):
    try:
        mod = importlib.import_module(name)
        print(f"{name}: import ok")
        return mod
    except Exception as exc:
        print(f"{name}: import failed: {type(exc).__name__}: {exc}")
        return None

maybe_apply_gfx1030_allowlist_patch()

torch = load("torch")
atom = load("atom")
aiter = load("aiter")

if torch is None:
    sys.exit(10)

print("torch:", torch.__version__)
print("hip:", getattr(torch.version, "hip", None))
print("cuda_available:", torch.cuda.is_available())
print("device_count:", torch.cuda.device_count())

if not torch.cuda.is_available():
    sys.exit(11)

for idx in range(torch.cuda.device_count()):
    print(f"device[{idx}]:", torch.cuda.get_device_name(idx))

x = torch.ones((16, 16), device="cuda")
y = x @ x
torch.cuda.synchronize()
print("tiny_matmul_sum:", float(y.sum().item()))

if atom is None or aiter is None:
    sys.exit(12)

if os.getenv("AITER_RUN_TINY_OP") == "1":
    a = torch.arange(16, device="cuda", dtype=torch.float16)
    b = torch.ones_like(a)
    if hasattr(aiter, "add"):
        z = aiter.add(a, b)
    else:
        from aiter.ops.aiter_operator import add
        z = add(a, b)
    torch.cuda.synchronize()
    max_err = (z - (a + b)).abs().max().item()
    print("aiter_add_max_err:", float(max_err))
    if max_err != 0:
        sys.exit(13)

probe_failures = []

def check_close(name, got, ref, atol=1e-2, rtol=1e-2):
    torch.cuda.synchronize()
    max_err = (got.float() - ref.float()).abs().max().item()
    print(f"{name}_max_err:", float(max_err))
    if not torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol):
        raise RuntimeError(f"{name} mismatch: max_err={max_err}")

def run_probe(name, fn):
    try:
        fn()
        print(f"{name}: pass")
    except Exception as exc:
        print(f"{name}: fail: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        probe_failures.append(name)

def probe_silu_and_mul():
    import torch.nn.functional as F

    x = torch.linspace(-2, 2, steps=64, device="cuda", dtype=torch.float16).reshape(2, 32)
    out = torch.empty((2, 16), device="cuda", dtype=torch.float16)
    aiter.silu_and_mul(out, x, 0.0)
    ref = F.silu(x[:, :16]) * x[:, 16:]
    check_close("aiter_silu_and_mul", out, ref)

def probe_rms_norm():
    import torch.nn.functional as F

    x = torch.randn((2, 64), device="cuda", dtype=torch.float16)
    weight = torch.randn((64,), device="cuda", dtype=torch.float16)
    got = aiter.rms_norm(x, weight, 1e-5)
    ref = F.rms_norm(x, (64,), weight=weight, eps=1e-5)
    check_close("aiter_rms_norm", got, ref, atol=2e-2, rtol=2e-2)

def rotate_half_neox(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def probe_rope_cached():
    x = torch.randn((4, 1, 2, 32), device="cuda", dtype=torch.float16)
    freqs = torch.randn((4, 1, 1, 16), device="cuda", dtype=torch.float16)
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    got = aiter.rope_cached_fwd(x, cos, sin, 0, True, False, False)
    cos_full = cos.repeat([1, 1, 1, 2])
    sin_full = sin.repeat([1, 1, 1, 2])
    ref = (x * cos_full) + (rotate_half_neox(x) * sin_full)
    check_close("aiter_rope_cached_fwd", got, ref, atol=2e-2, rtol=2e-2)

def probe_flash_attention():
    torch.manual_seed(1)
    q = torch.randn((1, 16, 2, 32), device="cuda", dtype=torch.float16)
    k = torch.randn((1, 16, 2, 32), device="cuda", dtype=torch.float16)
    v = torch.randn((1, 16, 2, 32), device="cuda", dtype=torch.float16)
    out, *_ = aiter.flash_attn_func(
        q,
        k,
        v,
        0.0,
        None,
        True,
        (-1, -1),
        None,
        None,
        False,
        return_lse=False,
        return_attn_probs=False,
        how_v3_bf16_cvt=2,
    )
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) / (32 ** 0.5)
    mask = torch.triu(torch.ones((16, 16), device="cuda", dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    ref = torch.einsum("bhqk,bkhd->bqhd", probs, v.float()).to(torch.float16)
    check_close("aiter_flash_attn_func", out, ref, atol=4e-2, rtol=4e-2)

def probe_paged_attention_common():
    from aiter.ops import attention

    torch.manual_seed(2)
    num_seqs = 1
    num_heads = 2
    num_kv_heads = 2
    head_size = 64
    block_size = 16
    max_seq_len = 16
    num_blocks = 1
    dtype = torch.float16
    x = 16 // torch.empty((), dtype=dtype).element_size()

    query = torch.randn((num_seqs, num_heads, head_size), device="cuda", dtype=dtype)
    key_cache = torch.randn(
        (num_blocks, num_kv_heads, head_size // x, block_size, x),
        device="cuda",
        dtype=dtype,
    )
    value_cache = torch.randn(
        (num_blocks, num_kv_heads, head_size, block_size),
        device="cuda",
        dtype=dtype,
    )
    block_tables = torch.zeros((num_seqs, 1), device="cuda", dtype=torch.int32)
    context_lens = torch.full((num_seqs,), max_seq_len, device="cuda", dtype=torch.int32)
    max_num_partitions = 1
    tmp_out = torch.empty(
        (num_seqs, num_heads, max_num_partitions, head_size),
        dtype=dtype,
        device="cuda",
    )
    exp_sums = torch.empty(
        (num_seqs, num_heads, max_num_partitions),
        dtype=torch.float32,
        device="cuda",
    )
    max_logits = torch.empty_like(exp_sums)
    out = torch.empty_like(query)
    scale = head_size ** -0.5
    one = torch.ones((1,), device="cuda", dtype=torch.float32)

    got = attention.paged_attention_common(
        Q=query,
        K=key_cache,
        V=value_cache,
        exp_sums=exp_sums,
        max_logits=max_logits,
        tmp_out=tmp_out,
        block_tables=block_tables,
        context_lens=context_lens,
        block_tables_stride0=block_tables.stride(0),
        scale=scale,
        max_qlen=1,
        max_seq_len=max_seq_len,
        K_QScale_hip=one,
        V_QScale_hip=one,
        K_QScale_asm=one,
        V_QScale_asm=one,
        out_=out,
        qo_indptr=None,
        high_precision=0,
        kernelName=None,
        kv_cache_dtype="auto",
        kv_cache_tensor_dtype=dtype,
    )

    keys = key_cache[0].permute(2, 0, 1, 3).reshape(block_size, num_kv_heads, head_size)
    values = value_cache[0].permute(2, 0, 1).reshape(block_size, num_kv_heads, head_size)
    scores = torch.einsum("hd,khd->hk", query[0].float(), keys.float()) * scale
    probs = torch.softmax(scores, dim=-1)
    ref = torch.einsum("hk,khd->hd", probs, values.float()).unsqueeze(0).to(dtype)
    check_close("aiter_paged_attention_common", got, ref, atol=5e-2, rtol=5e-2)

if os.getenv("AITER_RUN_EXTENDED_OPS") == "1":
    selected = {
        item.strip()
        for item in os.getenv("AITER_EXTENDED_PROBES", "silu,rms,rope").split(",")
        if item.strip()
    }
    if "silu" in selected:
        run_probe("silu_and_mul", probe_silu_and_mul)
    if "rms" in selected:
        run_probe("rms_norm", probe_rms_norm)
    if "rope" in selected:
        run_probe("rope_cached_fwd", probe_rope_cached)

if os.getenv("AITER_RUN_ATTENTION_PROBE") == "1":
    run_probe("flash_attn_func", probe_flash_attention)

if os.getenv("AITER_RUN_PAGED_ATTENTION_PROBE") == "1":
    run_probe("paged_attention_common", probe_paged_attention_common)

if probe_failures:
    print("probe_failures:", ",".join(probe_failures))
    sys.exit(14)
PY
