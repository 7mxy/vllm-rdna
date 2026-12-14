# Reproducing the recorded source configuration

This repository preserves the deployed implementation and qualification evidence.
Publication performed no GPU experiment, service restart, package install into
the active venv, or kernel optimization. A relocated checkout and newly compiled
binaries require their own qualification before deployment.

## Revision and layout

The root runtime is `opengfx1030/vllm-rdna@9031c79a047b54d19e96b2105c74e7c45fa3be1e`
plus local changes to `model_state.py`, the MLA indexer workspace cap and
`rocm_aiter_mla_sparse.py`. The published history retains the existing
`deepseek-v4@44d839ef661f4b667915ee1f777ed0e6f40e5650` ancestor. Main runtime
overlays come from the immutable `20261213-combo`, not kernel-lab HEAD.

`provenance/production-source-manifest.json` maps every selected source file to
its original SHA256 and published SHA256. Path literals are sanitized to
`/opt/deepseek-v41` placeholders. The original lab REVISIONS/PINS and saved
receipts stay unchanged on the source machine. A publication commit is a new
identity: it must not be substituted into historical preflight evidence.

## Environment and vLLM build

Use a separate host or environment with Python 3.12, the gfx1030 ROCm 10.1
PyTorch build and the versions in `environment/requirements.txt`. The complete
observed installed distribution inventory is retained, including stale duplicate
vLLM metadata: the process loads the editable v0.34 tree, not the leftover v0.31
metadata entry. No inference import was needed to inventory the running venv.

```bash
uv venv --python 3.12 .venv-reproduction
export VENV="$PWD/.venv-reproduction"
# ROCM_WHEELHOUSE must contain the matching AMD/TheRock gfx1030 wheels.
uv pip install --python "$VENV/bin/python" --find-links "$ROCM_WHEELHOUSE" \
  -r engineering/environment/requirements.txt
export VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH=gfx1030
export ROCM_HOME="$VENV/lib/python3.12/site-packages/_rocm_sdk_devel"
export ROCM_PATH="$ROCM_HOME" HIP_PATH="$ROCM_HOME" HIP_ROOT_DIR="$ROCM_HOME"
export CMAKE_HIP_COMPILER="$ROCM_HOME/bin/hipcc"
export PATH="$ROCM_HOME/bin:$VENV/bin:$PATH"
export SETUPTOOLS_SCM_PRETEND_VERSION=0.34.0+rdna.rocm101
export MAX_JOBS=8 ENABLE_CK=0 VLLM_USE_PRECOMPILED=0
uv pip install --python "$VENV/bin/python" --no-build-isolation --no-deps -e .
"$VENV/bin/python" engineering/scripts/verify_sources.py
```

The wheelhouse distribution URL/checksum set was not recovered. The version
inventory is exact evidence of the observed packages, not a guarantee that
generic PyPI can supply these ROCm wheels. Historical container definitions
remain under `docker/`; no container matching this host deployment was found,
so they must not be called a qualified production image.

## Models

`models/` contains config, tensor/offset manifests, drafter index and checksums,
never tensors. The target is V4.1 Flash **1017**: IQ2_XS-family GSQ-RCO GGUF routed
experts (individual tensors include IQ2_XXS), all 384 experts, original dense and
DSpark tensors from the assembled REAP192 checkpoint, and IQ4_NL Engram.
`production/native/kp_v41/iq2port/make_iq_model.py` and `make_local_hybrid.py`
preserve the existing assembly implementation; adapt storage roots in a copy.

The original target GGUF and dense-checkpoint remote revisions were not stored
in the hybrid directory. Their recovery remains a reproducibility limitation.
The drafter download revision is recovered from saved Hugging Face metadata;
the four local shard checksums are retained. For an explicit download:

```bash
"$VENV/bin/python" engineering/scripts/download_weights.py drafter --output /data/drafter
# Target requires the verified immutable revision rather than floating main:
"$VENV/bin/python" engineering/scripts/download_weights.py target \
  --revision "$VERIFIED_TARGET_REVISION" --output /data/target-gguf
```

No model download was performed by this publication. Check the external model
licences at the chosen revisions. Config files and filenames alone cannot
establish equality of all original weight bytes.

## Native source recovery and builds

The build receipts identify actual `-O3 -std=c++17`, gfx1030 offload, HIP common
flags and compiler/library include paths. The mHC source used for **m5** was
recovered as `kp_mhc.cu.m5-backup`; the live lab `kp_mhc.cu` has moved on.
IQ k32_h5g, GEMV g5, indexer x1, route r4, direct gather ga2, fused reduce gf3 and
split-K prototype0a have source/build hash mappings in the manifest and receipts.

```bash
"$VENV/bin/python" engineering/scripts/materialize_layout.py \
  --output /data/dsv41-reproduction --venv "$VENV" \
  --model /data/V41-IQ2XS-hybrid-local --engram /data/Engram-IQ4_NL.gguf
for kernel in iq gemv mhc idx route direct-gather fused-reduce splitk; do
  "$VENV/bin/python" engineering/scripts/build_native.py \
    --layout /data/dsv41-reproduction --kernel "$kernel"
done
```

**Remaining clean-rebuild blocker:** the mapped historical `kp_gred_g2.so`
bootstrap/transport library has a recorded binary hash, but its exact original
source hash `f771b1d974a7624ef3ffe9a1defbd9d034777194e8419ddb627e1a1b8baef05e`
was not found. The newer `kp_gred.cu` is included and implements the same general
protocol, but is not presented as that exact source. `build_native.py --kernel
transport --transport-source PATH` deliberately requires the historical hash.
No binary is redistributed to conceal this gap.

Original loaders also embed historical binary SHA256 guards. A fresh compiler
build can have a different binary hash; do not erase a guard and claim the
original receipt still applies. A new source/build attestation and historical
numerical gates are required before creating a new deployment configuration.

## Validation commands

CPU integrity checking is safe without weights:

```bash
"$VENV/bin/python" -B engineering/scripts/verify_sources.py
```

The experimental branch includes all existing CPU DFly2 regressions and the
reference implementation. From `engineering/dfly2-lab/dfly2`:

```bash
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 \
  PYTHONPATH="$PWD:$PWD/../../AngelSpec" \
  DFLY2_TEST_RUNNER="$REPOSITORY/vllm/v1/worker/gpu/model_runner.py" \
  "$VENV/bin/python" -B -m unittest discover -p 'test_*cpu.py'
```

For a separately launched qualified test endpoint, correctness clients are
`validation/v41_correctness.py BASE OUTPUT` and
`validation/prefix_probe.py --expect-prefix on --base BASE --out DIR
--reference REFERENCE`. Keep matching frozen reference receipts locally;
private output arrays were excluded from Git. Benchmark tools and methodology
are in `benchmarks/` and `BENCHMARKS.md`. Inference clients use GPU resources;
none were run as part of publication.

## Hardware and troubleshooting

Four V620 cards provide 32 GB VRAM each (128 GB aggregate). The observed
production config uses TP4/EP4, max length 450560, FP8 KV, DSpark depth 3,
PIECEWISE capture sizes `[1,2,4,8,12,16]`, prefix retention/alignment 2048,
4K batched prefill, hot experts 51, EPOOL 25 GiB/rank, pin pool 2 GiB and NVMe
Engram. The launcher's historical RAM branch threshold of 240 GiB is not
evidence that 128 GB system RAM works. Shared memory needs about 110 GiB free;
NVMe model data and cold expert host memory are substantial.

Use `deployment/dsv41.service.example` only after qualification; the sanitized
original unit/drop-ins are historical context. Never run archived `apply.sh`,
rollback or window scripts against an active production host as installation.

If cache hooks disappear, check that the DFly2 overlay chains the frozen runner
hook; its historical omission caused a 31-to-19 tok/s regression. If token IDs
agree but logprobs diverge, reject the bitwise gate and check canonical indices,
split geometry and cache state. If the cold host pool cannot register, check
shared-memory capacity, pinning limits and the recorded host prerequisites.
Do not enable AITER, spoof another GPU architecture or change kernel arguments
to make a generic recipe appear to boot. The target's BF16/native-vector paths
are deliberate and scoped to this configuration.

## Publication regression notes

Portable production checks execute `test_kp_v41_gather_cpu.py` (105 synthetic
cases) and `test_swa_ckpt_cpu.py` (checkpoint retention/double-free assertions).
Historical Engram page-cache/async and decode-balance tests require excluded
model files or manifest fixtures and are preserved with those dependencies;
they are not advertised as fixture-free tests.

The inspected host exposed 230,748,788 KiB RAM through `/proc/meminfo`
(about 220.1 GiB). This is an observation of that host, not a qualification of
a 128 GB RAM configuration.

On the experimental branch, `scripts/run_lab_cpu_tests.py` creates a separate
source layout, uses copied model configuration metadata and inert artifact
existence placeholders, and runs the CPU and launcher-renderer regressions.
Those placeholders are never loaded and do not validate native binaries,
model loading, GPU execution or the historical preflight pins. Test-only path
portability edits and a reviewed synthetic TCP prompt fixture are documented
in that branch's source manifest. Original active tests remain unchanged.
