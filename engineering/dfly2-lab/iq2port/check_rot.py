"""Does GSQ-RCO keep the original weight basis? Compare GGUF dense tensors (dequantized) with the original fp8/bf16 tensors from REAP192."""
import json, struct, numpy as np, glob
from gguf import GGUFReader, dequantize
R='/opt/deepseek-v41/model-storage/models/DeepSeek-V4.1-Flash-1017-REAP192-assembled/'
ix=json.load(open(R+'model.safetensors.index.json'))['weight_map']
def st(k):
    f=R+ix[k]; b=open(f,'rb'); n=struct.unpack('<Q',b.read(8))[0]; h=json.loads(b.read(n)); m=h[k]; o0,o1=m['data_offsets']
    b.seek(8+n+o0); raw=np.frombuffer(b.read(o1-o0),dtype=np.uint8); return m['dtype'], m['shape'], raw
def fp8e4m3(u):
    u=u.astype(np.int32); s=np.where(u&0x80,-1.0,1.0); e=(u>>3)&0xF; m=u&7
    v=np.where(e==0, m/8.0*2.0**-6, (1+m/8.0)*2.0**(e-7)); v=np.where((e==15)&(m==7),np.nan,v); return s*v
def e8m0(u): return 2.0**(u.astype(np.float64)-127)
def fp8_block(k):
    dt,sh,raw=st(k+'.weight'); w=fp8e4m3(raw).reshape(sh)
    dt2,sh2,raws=st(k+'.scale'); s=e8m0(raws).reshape(sh2)
    bs0=sh[0]//sh2[0]; bs1=sh[1]//sh2[1]
    return w*np.repeat(np.repeat(s,bs0,0),bs1,1)
def bf16(k):
    dt,sh,raw=st(k); return (raw.view(np.uint16).astype(np.uint32)<<16).view(np.float32).reshape(sh)
G=sorted(glob.glob('/opt/deepseek-v41/cold-storage/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS/*IQ2_XS-0000[1-5]*.gguf'))
want={'blk.2.ffn_gate_shexp.weight':('layers.2.ffn.shared_experts.w1','fp8'),'blk.2.attn_q_a.weight':('layers.2.attn.wq_a','fp8'),
      'blk.2.attn_output_b.weight':('layers.2.attn.wo_b','fp8'),'blk.2.ffn_gate_inp.weight':('layers.2.ffn.gate.weight','bf16'),
      'blk.2.attn_compressor_kv.weight':('layers.2.attn.compressor.wkv.weight','bf16')}
for p in G:
    r=GGUFReader(p,'r')
    for t in r.tensors:
        if t.name in want:
            g=dequantize(t.data,t.tensor_type).astype(np.float64)
            k,kind=want[t.name]; o=fp8_block(k) if kind=='fp8' else bf16(k).astype(np.float64)
            if g.shape!=o.shape and g.T.shape==o.shape: g=g.T
            if t.name.endswith('ffn_gate_inp.weight'):
                # REAP kept 192 of 384 router rows: match each REAP row to its nearest GGUF row
                gn=g/np.linalg.norm(g,axis=1,keepdims=True); on=o/np.linalg.norm(o,axis=1,keepdims=True); c=(on@gn.T).max(1)
                print(t.name, t.tensor_type.name, 'router rows matched: min cos', c.min().round(6), 'mean', c.mean().round(6)); continue
            rel=np.linalg.norm(g-o)/np.linalg.norm(o); cos=(g*o).sum()/np.linalg.norm(g)/np.linalg.norm(o)
            print(t.name, t.tensor_type.name, g.shape, 'rel_err', round(float(rel),5), 'cos', round(float(cos),6))
