"""Cold-vs-cache-hit first-token logprob drift at the known-divergent 2568-token prompt. Writes $ARM_OUT/kp-pc-exact.json."""
import json, os, sys, urllib.request
BASE=sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:18321'
base=open('/opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j34.sh').read()
prompt="Here is a shell script:\n\n"+base[:6000]+"\n\nSummarize what environment flags control the reduce path:"
def run(salt):
    b={"model":"dsv4-flash","prompt":prompt,"max_tokens":8,"temperature":0,"logprobs":1}
    if salt is not None: b["cache_salt"]=salt
    r=json.load(urllib.request.urlopen(urllib.request.Request(BASE+'/v1/completions',json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=600))
    c=r["choices"][0]; return c["logprobs"]["tokens"],c["logprobs"]["token_logprobs"],r["usage"]["prompt_tokens"]
ta,la,pt=run("coldA"); t2,l2,_=run("coldA")  # 2nd = cache hit
d0=la[0]-l2[0]; mx=max(abs(la[i]-l2[i]) for i in range(len(la)))
out=dict(prompt_tokens=pt, token0_same=ta[0]==t2[0], delta0=round(d0,6), maxabs=round(mx,6),
         cold_lp=[round(x,5) for x in la], cachehit_lp=[round(x,5) for x in l2])
json.dump(out, open(os.path.join(os.environ.get('ARM_OUT','.'),'kp-pc-exact.json'),'w'), indent=1)
json.dump(dict(p2p_gather=True,_run_id=os.environ.get('DSV4_RUN_ID'),_revision=os.environ.get('DSV4_EXPERIMENT_REVISION')), open(os.path.join(os.environ.get('ARM_OUT','.'),'verdict.json'),'w'))
print('PC_EXACT', json.dumps(out)[:200])
