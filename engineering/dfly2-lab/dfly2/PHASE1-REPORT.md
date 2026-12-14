# DFly2 drafter acceptance probe: Phase 1 (prep only), 2026-12-12 22:40-23:00Z

No GPU work was done. I did not take `/tmp/dsv4-v620-performance.lock`, did not touch dsv4-c2 or prod, and did not delete anything I did not create.
Everything new is under `/opt/deepseek-v41/dfly2-data/`.

## 1. Disk
| mount | device | free | use |
|---|---|---|---|
| `/opt/deepseek-v41/archive` | nvme0n1p1 (Kingston DC1500M, **the only NVMe**) | 44 G before, **36 G after** | 96% |
| `/` | LVM on sda (SATA Intel) | 27 G | 94% |
| `/opt/deepseek-v41/model-storage` | sdb (SATA Kioxia) | 40 G | 91% |
| `/mnt/llm-models`, `/opt/deepseek-v41/cold-storage` | NFS (TrueNAS) | not used | |

Chosen directory: **`/opt/deepseek-v41/dfly2-data`**. It holds 8.3 G of model files plus 17 M of AngelSpec.

## 2. DFly2 drafter download: `/opt/deepseek-v41/dfly2-data/DS-V4.1-Flash-DFly2-B6`
- Hugging Face revision `018ab15e33c6af2a458f3a2bca25872e9ceb7e5a`, Apache-2.0, 8,847,764,306 bytes, 4 shards plus config, index and README.
- Every file size matches the HF metadata. Every shard's sha256 matches its LFS sha256 (`/opt/deepseek-v41/dfly2-data/sha256.actual`).
  - **Shard 3 was corrupt on the first pass** (sha `7b629f30…`, expected `a2a1480d…`). The likely cause is two `hf download` processes writing into the same local dir; the log shows lock contention. I re-fetched it with `--force-download` and it now matches.
- An empty HF-cache stub with only `refs/main` also exists at `/mnt/llm-models/.cache/huggingface/hub/models--AngelSlim--DS-V4.1-Flash-DFly2-B6` (1.5 K, NAS). I did not create it and did not touch it.

### Drafter facts (config.json and weight headers)
- `text_config` is **field-for-field identical** to our target's `text_config`, apart from our DSpark fields (`dspark_*`). That covers 40 layers, compress_ratios, kv/index sources, index_topk 512, sliding_window 128, hc_mult 4 and yarn rope ×16.
- `dfly_config`:
  - block_size 6 (1 anchor + 5 drafts), causal_block false
  - **target_kv_layers = target_index_layers = [28, 32, 36]**, index_topk 512, mask_token_id 128799 (the same id as our `dspark_noise_token_id`)
  - rope theta 160000 (= `compress_rope_theta`), yarn ×16 at original 65536
  - mtp_fusion "slot0", hidden_correction (intermediate 5120), attentive_correction (gated, `block_kv_in` hidden_embed, max_block_slots 16)
  - dense_dtype bf16
- Weights: 3 draft layers (`model.layers.{0,1,2}.*`), each with:
  - mHC (`hc_attn_*` / `hc_ffn_*`, the same shapes as the target)
  - BF16 MLA attention: `wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`, `q_norm`, `kv_norm`, `attn_sink`. There is **no indexer and no compressor**.
  - BF16 shared expert
  - MoE with 128 routed experts, top-3, `gate.weight/bias/bias_vl`. The experts are **FP4 packed as I8 with E8M0 scales, the same layout as our DSpark (`mtp.*`) experts**.
  - Plus `model.hidden_correction.*` (MLP + attention, 0.50 GiB), `model.mtp_fusion.*` (eh_proj 5120×10240, gate, enorm, hnorm) and `model.final_norm`.
  - Embedding and LM head are shared with the target and not stored in the repo.
- Size: total 8.24 GiB = routed experts 6.72 + non-expert 1.52.
- Pairing check, CPU only. I took the cosine between our dequantised FP8 target weights and the drafter's BF16 weights:
  - draft layer 0↔target L28, 1↔L32, 2↔L36: `wkv` 0.72 / 0.71 / 0.72, `wq_a` 0.55 / 0.65 / 0.70, `attn_norm` 0.992 / 0.998 / 0.999
  - cross pairs: about 0.00
  - final_norm vs our `norm.weight`: 0.997
  - So the drafter was initialised from these exact target layers and then trained. The init is consistent with our V4.1 weights.
  - **Open question:** the README's base is `deepseek-ai/DeepSeek-V4.1-Flash`, and ours is the **`-1017`** revision. These checks cannot tell whether 1017 changed layers 28/32/36. Only the live acceptance probe will settle it.
- README claims (H20, TP8, γ=5, their own DSpark trained on the same recipe):
  - non-thinking T=0 general average τ: **DFly2 4.12** vs DSpark 3.81
  - long-context average: 3.74 vs 3.23
  - agentic average: 4.06 vs 3.35
  - thinking-on average: 3.51 vs 3.11
  - It is trained at 32K and claimed to generalise to 128K.
  - vLLM serving is listed as "support in progress". **There is no public serving implementation**, so we port the forward pass from AngelSpec.

## 3. AngelSpec: `/opt/deepseek-v41/AngelSpec`
- Shallow clone, commit `9f11dd0450c4` (2026-11-27). Nothing was pip-installed.
- Files that matter for the port:
  - `angelspec/config/dfly2_dsv41_flash_draft_config.json`: the drafter architecture.
    - It says `target_layer_ids [19, 27, 31, 35]`. These are captures at the **attention input of L20/28/32/36** and are used only in training, to recompute the target KV and indexer.
    - Other fields: `context_local_window 128`, `target_index_topk 512`, `enable_confidence_head` true. There are no confidence-head weights in the release.
  - `angelspec/models/target/dsv41_target.py`: the target KV-latent and indexer re-implementation. It is the reference for "what the drafter reads".
  - `angelspec/inference/engine/vllm_runtime_patch.py`, lines 1577-1700. These are the hidden-capture patches, written against **`vllm.models.deepseek_v41.nvidia.model`**:
    - `apply_dsv41_final_hidden_capture`: the final hidden is **the input of `self.norm`**, i.e. the hc-collapsed pre-norm hidden. It is explicitly *not* vLLM's mHC-mean aux.
    - `apply_dsv41_attention_input_capture`: uses a `self.attn` forward-pre-hook, `inputs[1]`.
  - `configs/vllm_dsv41_flash_dfly2.yaml`: the training-time target settings, including `swa_bounded_replay: false` and `enforce_eager`.
  - `angelspec/models/draft/dfly2.py` and `models/dfly.py` are thin (25 and 14 lines). The actual drafter layers live in the draft-model families (`offline_family.py`, `dflash.py`, `hy4_mla.py`). I have not read these yet; that is the Phase 2 port work.

## 4. Prod V4.1 target checkpoint
- Prod launcher: dsv4-c2 drop-in `zzz-v41-c1-topk-replay.conf` → `C1-step5/rollout-frozen-mhc4-wsm2/serve_auto.sh`
  → (at 220 GiB RAM) `cand3_lowram_sc4k_prefix.sh` → `serve_v41_iq.sh`.
- **`--model /opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local`** (SATA, 18 G). The files:
  - `kp-dense.safetensors`: 18.6 GB, 3801 tensors. These are all non-expert weights plus DSpark `mtp.0-2`.
  - `kp-iq-router.safetensors`: router gates.
  - `kp_iq_manifest.json`: the routed experts come from the GGUF `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO` IQ2_XS mix.
  - Engram comes from `/opt/deepseek-v41/archive/dsv41-engram/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`, read from NVMe.
- `config.json` → `text_config`:
  - `num_hidden_layers` 40
  - `compress_ratios` [0,0, 2×18 (L2-19), 1×20 (L20-39), 0,0,0], 43 entries (40 plus 3 MTP)
  - `kv_source_layer_ids` [2, 8, 14, 20]
  - `index_source_layer_ids` [2, 8, 14, 20, 24, 28, 32, 36]
  - `candidate_source_layer_id` 20 (candidate_topk_blocks 2048, block 8)
  - `index_topk` 512, index_n_heads 32, index_head_dim 128
  - `sliding_window` 128
  - `hc_mult` 4 (sinkhorn 20, eps 1e-6)
  - `rope_scaling` {yarn, factor 16, beta_fast 32, beta_slow 1, original_max_position_embeddings 65536}, rope_theta 10000, compress_rope_theta 160000
  - DSpark: num_nextn_predict_layers 3, dspark_block_size 5, target_layer_ids [37, 38, 39], 128 experts top-3
- **Non-expert weights of layers 20-36 are present at original precision** in `kp-dense.safetensors`. Key names have no `model.` prefix:
  - `layers.N.attn.{wq_a,wq_b,wkv,wo_a,wo_b}.{weight F8_E4M3, scale F8_E8M0 (32×32 blocks, ue8m0)}`
  - `layers.N.attn.{q_norm,kv_norm}.weight` BF16, `layers.N.attn.attn_sink` F32
  - `layers.N.attn.indexer.{wq_b.weight F8 + .scale, weights_proj.weight BF16}`
  - On L20 only, the KV and candidate source: `attn.compressor.{wkv.weight,norm.weight}` and `attn.indexer.{wk.weight,k_norm.weight}`
  - `layers.N.{attn_norm,ffn_norm}.weight` BF16
  - `layers.N.hc_{attn,ffn}_{fn F32[24,20480], base F32[24], scale F32[3]}`
  - `layers.N.ffn.shared_experts.w{1,2,3}` F8 + scale
  - Top-level: `embed.weight` BF16 [129280,5120], `head.weight` BF16, `norm.weight` BF16
  - About 2.66 GiB for layers 20-36.
  - **There is no `hc_head` tensor. V4.1 has no learned hc_head:** the final collapse uses the last layer's FFN pre-mix (comment at amd/model.py:878-879).
  - These dense weights originally came from the REAP192 checkpoint (`/opt/deepseek-v41/cold-storage/models/DeepSeek-V4.1-Flash-1017-REAP192-MXFP4`, NFS, 146 G). REAP only pruned experts.
- **The original deepseek-ai full safetensors are not on local disk.** What exists:
  - Engram shards 47/48 only: `/mnt/llm-models/dsv41-engram-fp8-cold` (NAS)
  - One reference shard: `/opt/deepseek-v41/model-storage/hi2-test/ref/model-00023-of-00048.safetensors`
  - Both are the 1017 revision. The rest exists only as GGUF quants and the REAP192 MXFP4 copy.

## 5. Hook points in our vLLM fork (`/opt/deepseek-v41/vllm-rdna`, HEAD 9031c79a0)
On ROCm, `vllm/models/deepseek_v41/__init__.py` selects **`amd/model.py`** and `amd/dspark.py`. The arm0hook / c1hook do not replace the decoder-layer forward. They patch `amd.rocm` (attention kernels), `attention` (attn_replay, PREFILL_CHUNK), `decoder_replay_layers`, MoE and linear.

Paths below are relative to `vllm/models/deepseek_v41/`.

**(a) Attention input (attn_norm output after the mHC pre-mix)**
- `amd/model.py:314` is `DeepseekV4DecoderLayer.forward`.
- mHC pre runs at :354-452. The norm is either fused into `mhc_pre` (`fuse_seam_norm`, `norm_weight=self.attn_norm.weight`) or done separately at **:453-454** (`if not fuse_attn_norm: x = self.attn_norm(x)`).
- **`amd/model.py:459` `x = self.attn(positions, x, None)`**: `x` here is exactly the attention input. A forward-pre-hook on `self.attn` (args[1]) gets it, which is what AngelSpec does.
- Layer index: `extract_layer_index(prefix)` at :214.
- Under prod bounded replay, layers 20-39 run through `_run_replay_layers` (:961+) and `DecoderReplayLayers` (`decoder_replay_layers.py`). In eager prefill steps these see only each request's last 128 rows. Decode is unaffected.

**(b) Final pre-norm hidden (what DFly2 calls the last-layer hidden)**
- **`amd/model.py:881` `hidden_states = torch.ops.vllm.hc_collapse_triton(hidden_states, pre_mix)`**, then **:882 `self.norm(hidden_states)`**. Tap the value between those two lines.
- `_mtp_hidden_buffer` at :873-875 is the *uncollapsed* [T, 4×5120] hc stream that DSpark uses. It is not the DFly2 input.

**(c) aux_hidden_state_layers**
- It exists: `vllm/model_executor/models/interfaces.py:1630` (EagleModelMixin `set_aux_hidden_state_layers`).
- amd capture loop: `amd/model.py:928-935`. It captures `mhc_post(...).mean(dim=1)`, the **mHC mean and not the attention input**. Replay-segment captures are at :967 / :996.
- The return paths are :883-884 and :850 (`late_aux`).
- The nvidia model has the `capture_previous_aux=` kwarg that AngelSpec patches (`nvidia/model.py:1238`); **amd/model.py does not have it**, so AngelSpec's patch will not apply as-is. We need a small amd-specific hook.

**What the drafter needs at serving time, and the traps**
1. **Top-k of L28, L32 and L36 separately.** `topk_indices_buffer` is ONE shared [MNBT, 512] int32 buffer (`amd/model.py:562`), passed to every layer (:608) and **overwritten by each index-source layer in turn** (`attention.py:380-381, 490, 1381-1388`). After the forward it only holds L36's top-k.
   - We need per-layer snapshots after L28, L32 and L36: 3×8 MiB at MNBT 4096.
   - L24-36 indexers use two-level candidate filtering from L20 (`candidate_block_buffer`, :575).
2. **KV.** L28/32/36 own only their 128-token SWA KV (`swa_cache_layer`). The compressed (ratio 1) latent is shared from kv_source **L20** (`attention.py:395-424, 505-554`). DFly2 reads L20's shared compressed KV at the top-512 of each paired layer, plus that layer's own SWA window.
3. Prod `ATTN_REPLAY=1` (`kp_v41_attn_replay`) packs top-k inside the captured graph. We must check that it still materialises per-layer indices we can snapshot.
4. Bounded replay is on in prod (window 128, log: "layer 20 writes its KV for every token, … 21-39 run on each request's last 128 tokens"). AngelSpec trained its target with replay off. This should not matter for decode, but L28-36 top-k for prompt rows outside the last 128 is never computed. DFly2 only needs the row before the anchor.

## 6. DSpark drafter (current prod)
- Weights: `mtp.0`, `mtp.1`, `mtp.2` inside `/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local/kp-dense.safetensors`.
  - 3 layers, each with 128 routed experts top-3: FP4 as I8 + E8M0, 6.72 GiB.
  - Attention FP8 E4M3 / E8M0 32×32 plus shared expert FP8: 0.66 GiB non-expert. Total 7.39 GiB.
  - `main_proj` / `main_norm` combine the aux hidden of L37/38/39. Block 5 with a Markov head (rank 256).
- Code: `vllm/models/deepseek_v41/amd/dspark.py`, plus kp hooks `kp_v41_dspark_*` and the `DRAFT_ALIGN_GLOBAL=1` fix.
- Prod: `--speculative-config {"method":"dspark","num_speculative_tokens":3}`.
- VRAM:
  - Draft dense parts run replicated (TP=1) and routed experts are EP-sharded 32/128 per rank. That is about 0.66 + 6.72/4 ≈ **2.3-2.4 GiB per GPU (estimate from tensor sizes; not measured separately)**.
  - Whole-model load is 25.66 GiB per rank (FT run 20261212T213719Z log). KV is only about 1.5 GiB per rank.
  - **VRAM is the binding constraint**: DFly2 at 1.52 GiB replicated + 6.72/4 ≈ 3.2 GiB per GPU if loaded alongside DSpark, or swapped for it.
- **Live acceptance**, k=3, prod config, ft30_driver gate workload. That workload is the frozen texts plus long logprobs plus prefix A/B plus c1/c2/c4. I aggregated the SpecDecoding lines across **12 exact-PASS runs today** (`/opt/deepseek-v41/kernels/kp_v41/arm0/out/20261212T1311Z…T2137Z/serve.log`, about 16.3K drafted tokens each):
  - **mean accepted length 2.42-2.44**
  - **per-position acceptance 0.707-0.714 / 0.453-0.460 / 0.261-0.266**
  - Very stable from run to run.
  - Older reference points (RUNLOG): the 16-prompt MD-align A/B after the EP-align fix gave aggregate draft acceptance 0.631 and mean length 2.89 (11-28). A cand3 stability run gave 0.825 (repetitive text).
  - FT81 depth sweep (12-12): spec4 gave mean length 2.5 and spec2 lost speed. Both NOT exact and both rejected; spec 3 stays.
- **The 16-prompt set** is inline in `/opt/deepseek-v41/rebase-evidence/moe-bench/multi_decode.py`: 16 prompts, 400 greedy tokens each, c1 over 8, c2 over 4 pairs. **No reference outputs are stored for it**; it only reports tok/s.
- The current exactness gate with frozen reference texts is `/opt/deepseek-v41/ar-opt/finetune/ft30_driver.py`. It calls `window_driver.py` (frozen texts, parity, long logprobs) and `prefix_ab.py` against `prefix-ref-prod.json` in the same dir. Per-run outputs go to `…/arm0/out/<ts>/{correctness.json, c1.txt, c2*.txt, parity/}`.
- Note: the README's "DSpark 3.81" is AngelSpec's own DSpark at γ=5 on H20 with an unquantised target. It is not our shipped DeepSeek DSpark at k=3 on the IQ2 target. **Compare DFly2 against our 2.43 / 0.71-0.46-0.26 on the same workload, not against the README.**

## 7. RAM and /dev/shm (22:40Z, with the tuning thread's arm0 instance up)
- `free -g`: total 220, used 144, **free 7, available 75** (buff/cache 176, shared 105). A later check showed free 22 / available 89. Swap 6 of 71 used.
- `/dev/shm`: **102-103 G used of 200 G** (98 G free). This is the kp-v41 epool, gred and dmaars segments of the running arm0 instance (pid 282815).

## Phase 2 inputs, short list
- Port the DFly2 drafter forward (3 mHC MoE layers + mtp_fusion + hidden_correction) from AngelSpec into an amd spec-decode method. Reuse the DSpark expert kernels, since the FP4 layout is identical.
- Add hooks: per-layer top-k snapshot for L28/32/36, the pre-norm final hidden tap at amd/model.py:881, and read access to L20's compressed KV plus the SWA KV of L28/32/36.
- First measurement: offline, teacher-forced per-position acceptance on dumped prod generations. This needs no serving changes. After that, a live probe on the ft30 workload against the 2.43 / 0.71-0.46-0.26 baseline.
