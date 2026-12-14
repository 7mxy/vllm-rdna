"""Summarise forward-07 32K profile evidence (CPU-only, read-only on raw data)."""
import json,collections,statistics as S
from pathlib import Path
R=Path(__file__).resolve().parent;A=R/'attempt-07-records/attempt';E=A/'cells/prefill32k-profile/evidence'
def mean(v):
    v=[x for x in v if isinstance(x,(int,float)) and not isinstance(x,bool)];return S.mean(v) if v else None
recs=[];stage=collections.defaultdict(list);layer=collections.defaultdict(list);cov=collections.defaultdict(list)
for p in sorted(E.glob('prefill32k-step4*-pid*.json')):
    if '-csr' in p.name or '-admission-' in p.name: continue
    r=json.loads(p.read_text());recs.append(r);agg=collections.Counter()
    for s in r['stages']:
        if s['name'].startswith('attention.forward:'): layer[s['layer']].append(s['gpu_ms'])
        else: agg[s['name']]+=s['gpu_ms']
    for k,v in agg.items(): stage[k].append(v)
    for v in r['coverage']: cov[v['layer']].append(dict(v['statistics'],step=r['step']))
step=mean([r['step_gpu_ms_instrumented'] for r in recs]);att=mean([r['attention_interval_union_ms'] for r in recs])
st={k:dict(mean_ms=mean(v),min_ms=min(v),max_ms=max(v),n=len(v),share_of_step=mean(v)/step) for k,v in stage.items()}
csr=sum(st[k]['mean_ms'] for k in('canonicalize_indices','combine_indices','csr_pack'))
even=[mean(v) for l,v in layer.items() if l>=2 and l%2==0];odd=[mean(v) for l,v in layer.items() if l>=2 and l%2==1]
timing=dict(status="MEASURED_32K_UNDER_INSTRUMENTATION (forward-07)",case="prefill32k",steps=[40,41],ranks=4,records=len(recs),
 context_at_step="max_full_sequence_length 20400 at step 40 (512-token prefill chunks)",step_gpu_ms_instrumented_mean=step,
 attention_interval_union_ms_mean=att,attention_share_of_step=att/step,observed_attention_layers=len(layer),stages_summed_over_layers=st,
 csr_preparation_ms=csr,csr_preparation_share_of_step=csr/step,kv_gather_ms=st['gather_dequant_materialize']['mean_ms'],
 kv_gather_share_of_step=st['gather_dequant_materialize']['mean_ms']/step,sparse_kernel_ms=st['sparse_attention_kernel_inclusive']['mean_ms'],
 sparse_kernel_share_of_step=st['sparse_attention_kernel_inclusive']['mean_ms']/step,
 per_layer_attention_forward_ms=dict(layer0=mean(layer[0]),layer1=mean(layer[1]),even_2_42_mean=mean(even),odd_3_41_mean=mean(odd)),
 caveats=["Nested intervals are not additive; stage shares are upper-level attributions, not a partition",
          "Instrumented eager timing; graph replay not attributed","Single 32K case, steps 40/41 x 4 ranks","131K NOT RUN"])
(R/'attention-stage-timing.json').write_text(json.dumps(timing,indent=2))
keys=('total_consumed_CSR_entries','unique_logical_KV_rows','eligible_KV_rows','materialized_KV_rows','coverage','duplication',
      'potentially_avoidable_logical_rows','hypothetical_avoidable_output_bytes','gather_output_requested_bytes','adjacent_reuse_fraction')
cv={str(l):dict({k:mean([r.get(k) for r in rows]) for k in keys},complete_prefix_all=all(r.get('complete_prefix') for r in rows),n=len(rows),
    by_step={str(s):{k:mean([r.get(k) for r in rows if r['step']==s]) for k in keys} for s in (40,41)}) for l,rows in sorted(cov.items())}
(R/'csr-coverage.json').write_text(json.dumps(dict(status="MEASURED_32K (forward-07); traffic UNRESOLVED (requested bytes, not DRAM)",layers=cv,raw=str(E)),indent=2))
req=json.loads((A/'requests.json').read_text())['prefill32k']
(R/'numerical-results.json').write_text(json.dumps(dict(prefill32k=dict(numerical=req['numerical'],observer_wall_ratio=req['observer_wall_ratio'],
  reference_ttft_s=req['reference']['ttft_s'],profile_ttft_s=req['instrumented']['ttft_s'],profile_cache_proof=req['instrumented']['cache_proof'],
  reference_from="attempt-05 (cross-window)"),prefill131k="NOT RUN"),indent=2))
rec=json.loads((A/'recovery.json').read_text())
(R/'attempt07-result.json').write_text(json.dumps(dict(attempt="forward-07",authorisation="User 2026-11-18T09:56:58Z 'run on gpu'",started_utc="2026-11-18T09:57:44Z",
 status="PARTIAL_32K_PROFILE_MEASURED_GATE_FALSE_REJECT_J40_RESTORED",
 gate_bug="fresh_process attribution glob counted 8 admission files as timing records (16!=8); fixed via attribution_records() + GateRegression test",
 why_not_corrected_in_window="fresh_process.py is outside forward_recovery permitted correction files and not reloaded; 300 s wait expired",
 memory_admission="ADMITTED on all 4 ranks, steps 40/41",cpu_tests=115,
 j40_restored=dict(verified_utc=rec['verified_utc'],http=200,workers=sorted(rec['verification']['phase_a']['identities']),
   max_model_len=rec['verification']['max_model_len'],rollback=rec['rollback_readiness']['passed']),
 cleanup=dict(ipc=rec['ipc_cleanup'],orphan_shm_removed="kp-a2a-j46-fresh-04-prefill32k-profile (unmapped)")),indent=2))
print(json.dumps(dict(step=step,att=att,csr=csr,gather=timing['kv_gather_ms'],kernel=timing['sparse_kernel_ms'],layers=timing['per_layer_attention_forward_ms']),indent=1))
print(json.dumps({l:{k:v[k] for k in('coverage','duplication','unique_logical_KV_rows','eligible_KV_rows','adjacent_reuse_fraction')} for l,v in cv.items()},indent=1))
