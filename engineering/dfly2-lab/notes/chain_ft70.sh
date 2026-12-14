#!/usr/bin/env bash
# FT22: run the DMA pipeline with bit-checked compact expert output and route reduction.
set -uo pipefail
K=/opt/deepseek-v41/kernels/kp_v41; F=/opt/deepseek-v41/ar-opt/finetune; R=/opt/deepseek-v41/rebase-evidence/RUNLOG.md
cd $K
note(){ echo "- $(date -u +%H:%MZ) $*" >> $R; echo "$(date -u +%FT%TZ) $*" >> $F/chain.log; }
EA='--no-enable-extensible-kv-cache --enable-auto-tool-choice --tool-call-parser deepseek_v41 --long-prefill-token-threshold LPT --compilation-config {"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,12,16]} --speculative-config {"method":"dspark","num_speculative_tokens":3}'
# = prod/k734/cand3_full_fuse12.sh
fuse12=(ENGRAM_IQ4=/opt/deepseek-v41/archive/dsv41-engram/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf IQ_BALANCE=1 SPLITK_CAP=4294967296
  IQ_HOT_HIST=$K/arm0/hist-iq1 GEMV_MAX_ROWS=16 NO_EAGER=1 AG_VIA_GRED=1 GEMV=1 MHC=1 GRED=1 OFFLOAD_GB=0 HOTCOLD=0
  IQ_STREAM_LOAD=1 INDEXER_DETERMINISTIC=1 IQ_ROUTE=1 IQ_GROUP_CAP=1 IQ_RELEASE_TEMPS=1 IQ_ROUTE_LIB=$K/route/build/r4/kp_route_r4.so
  IQ_FUSED_QDQ=1 TILED_PREFILL=1 DMA_AR=1 GEMV_LIB=$K/gemv/build/g5/kp_gemv_g5.so GEMV_SPLITK=1 GEMV_GATE=1 IQ_XCHG=1 IQ_BAL=1
  IQ_H5=1 IQ_HS3=1 FUSED_ACT=1 IDXTRIM=1 IDXK=$K/idxk/build/x1/kp_idx_x1.so PCHUNK=1 IQ_LRU=21 IQ_HOT=50 PINPOOL_GB=28
  IQ_LIB=$K/iq2port/kern/build/k19/kp_iq_k19.so LRU_POLICY=lfu DRAFT_ALIGN_GLOBAL=1 IQ_ROUTE2=1 IQ_COMBINE2=1
  SERVE=../../../dsv41-ar-opt/finetune/C1-step5/serve.sh REF_OUT= MIN_AVAIL_GB=4 BOOT_ITERS=360 PROD_RESTORE_WAIT=3600
  CORRECTNESS_DRIVER=$F/ft32_driver.py CORRECTNESS_TIMEOUT=3600 LONG_REF=$F/FT16-prodref-long.json TEXT_REF=$F/FT11-prodbase/texts.json C1_REPEAT=1)

# FT26c/d (Claude: FT26a 8K/HOT47 needed 1.2 GiB KV for 450K, had 0.73 (max 171K); FT26b 4K/HOT50 needed 0.98, had 0.82 (max 354K)).
# FT26 (Claude, 2026-12-09): superchunk prefill at FULL context (MAXLEN 450560), low-RAM (224 GB) host.
# FT25mem: 8K steps peak = 8K-row residual/mHC buffers 1.68 GiB (inherent) + matrix-pipeline staging 0.60 GiB (optional).
# a = 8K steps, no pipeline slots, HOT 47.  b = 4K steps, no pipeline slots, HOT 50. Both: slice 2048, compact down, fp32 sum, direct gather, k29.
lowram=(ENGRAM_NVME=1 PINPOOL_GB=2)
sc=(SLICE_ROWS=2048 XCHG_SLICED=1 GATHER_SLICED=1 XCHG_CAP=12288 DIRECT_GATHER_MAX_ROWS=2048 XCHG_SUM_FP32=1 IQ_COMPACT_DOWN=1 HS3_UNROLL_STORE=1
  IQ_LIB=$K/iq2port/kern/build/k29_hsout/kp_iq_k29_hsout.so DIRECT_GATHER_LIB=$K/../kp_gred/build/ga2/kp_gred_ga2.so IQ_SELFCHECK=0)
run(){ local arm=$1 keep=$2; shift 2
  local st=$F/$arm-state; mkdir -p $st
  note "$arm start: $*"
  ARM=$arm env "${fuse12[@]}" "${lowram[@]}" "${sc[@]}" MAXLEN=450560 "$@" $keep C2_OVERLAP=1 \
    LONG_OUT=$F/$arm-long.json TEXT_OUT=$F/$arm-texts.json V41_OWNER_STATE_DIR=$st bash arm0/window_tune.sh > $F/$arm.window.log 2>&1
  local rc=$? out=$(cat $st/out-dir 2>/dev/null)
  local res=$( [ -s "$out/correctness.json" ] && python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print({k:d.get(k) for k in ('parity','text_same_as_ref','prefill','c1','c1b','c2_agg','c2_overlap_agg','kv_pool_tokens')}, 'long rc', (d.get('long') or {}).get('rc'))" "$out/correctness.json" 2>&1 )
  note "$arm exit $rc ($out): $res; $(grep -h 'GPU KV cache size\|Available KV cache memory' $out/serve-arm.log 2>/dev/null | grep -v 'TP[123]' | sed 's/.*INFO //' | tr '\n' ' ' | cut -c1-250)"
}
# FT70 (Claude 2026-12-11): fresh startup-profile memory breakdown with current code (FT25mem 12-09 is stale: slice cat fix since).
# a = prod 4K@450K lmb128; b = 8K@131K (FT68a config). Read with kp_v41/memprof_report.py -> what makes 8K cost ~1 GiB/GPU more.
M=$F/FT70mem; mkdir -p $M  # rerun 2026-12-11 after MEMPROF forwarding fix in C1-step5/serve.sh
EA8="${EA/LPT/8192} --enable-prefix-caching --prefix-cache-retention-interval 2048"
EA4="${EA/LPT/4096} --enable-prefix-caching --prefix-cache-retention-interval 2048"
B="ATTN_REPLAY=1 ATTN_REPLAY_CHECK=3 TRIM_CACHE=2048 TOPK_REPLAY=0 LFU_DECAY=0.95 LFU_ADMIT=2 PREFIX_ALIGN=2048 ENGRAM_NVME_BATCH=1 MHC_LIB=/opt/deepseek-v41/kernels/kp_v41/mhc/build/m5/kp_mhc_m5.so MHC_SPLIT4=1 GRED_FUSED=1 IQ_NOZERO_UP=1 INDEXER_LOGITS_MB=128 CORRECTNESS_DRIVER=$F/mem_driver.py CORRECTNESS_TIMEOUT=600"
run FT70a-mem-prod4k "" $B MEMPROF=$M/A EPOOL_GB=25 GPU_UTIL=0.96 IQ_HOT=49 EXTRA_ARGS="$EA4" MNBT=4096
run FT70b-mem-8k131k "" $B MEMPROF=$M/B EPOOL_GB=26 GPU_UTIL=0.97 IQ_HOT=47 EXTRA_ARGS="$EA8" MNBT=8192 MAXLEN=131072
for x in A B; do [ -f $M/$x/rank0.pickle ] && timeout 900 python3 /opt/deepseek-v41/kernels/kp_v41/memprof_report.py $M/$x/rank0.pickle --top 25 --depth 3 > $M/$x-report.txt 2>&1; done
note "FT70 done: $(head -1 $M/A-report.txt 2>/dev/null) | $(head -1 $M/B-report.txt 2>/dev/null); prod health $(curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health)"
