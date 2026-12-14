"""Bitwise run-to-run determinism probe for candidate GEMM ops (read-only, no model).

Answers Q-a: is a fixed-shape GEMM reproducible run-to-run on this ROCm stack?
No server, no model weights, bounded memory, ~1 minute.

Usage: ./.venv/bin/python scripts/probe-gemm-determinism.py
"""
import torch

torch.manual_seed(0)
dev = "cuda"
REPS = 40

SHAPES = [
    (1, 16384, 24), (2, 16384, 24), (4, 16384, 24), (17, 16384, 24),
    (64, 16384, 24), (256, 16384, 24), (257, 16384, 24), (512, 16384, 24),
    (512, 4096, 4096), (512, 2048, 2048),
]


def probe(tag, shape, dtype):
    A = torch.randn(shape[0], shape[1], device=dev, dtype=torch.float32).to(dtype)
    B = torch.randn(shape[1], shape[2], device=dev, dtype=torch.float32).to(dtype)
    outs = []
    for _ in range(REPS):
        outs.append((A @ B).clone())
    torch.cuda.synchronize()
    base = outs[0]
    n_diff = sum(1 for o in outs[1:] if not torch.equal(o, base))
    md = max((o - base).abs().max().item() for o in outs[1:]) if n_diff else 0.0
    print(f"{tag:10s} {str(shape):20s} {str(dtype).split('.')[-1]:9s} diff={n_diff}/{REPS-1} max|d|={md:.3e}")


def sweep(tag):
    print(f"=== {tag} ===")
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        for s in SHAPES:
            probe(tag, s, dt)


sweep("default")

# Control: the deterministic chunked projection helper (ops.py:273-291) at the
# real mHC shape, to confirm it is stable at fixed shape.
print("=== control: chunked fp32 helper (mHC shape) ===")
x = torch.randn(17, 16384, device=dev, dtype=torch.float32)
fn = torch.randn(24, 16384, device=dev, dtype=torch.float32)
outs = []
for _ in range(REPS):
    o = torch.zeros((x.shape[0], fn.shape[0]), dtype=torch.float32, device=dev)
    for start in range(0, x.shape[-1], 512):
        end = min(start + 512, x.shape[-1])
        o = o + (x[:, None, start:end] * fn[None, :, start:end]).sum(dim=-1)
    outs.append(o.clone())
torch.cuda.synchronize()
base = outs[0]
n_diff = sum(1 for o in outs[1:] if not torch.equal(o, base))
md = max((o - base).abs().max().item() for o in outs[1:]) if n_diff else 0.0
print(f"{'chunked':10s} {'(17,16384,24)':20s} {'float32':9s} diff={n_diff}/{REPS-1} max|d|={md:.3e}")

print("=== with deterministic-algorithms + reduced-precision-reduction OFF ===")
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
sweep("detmode")
