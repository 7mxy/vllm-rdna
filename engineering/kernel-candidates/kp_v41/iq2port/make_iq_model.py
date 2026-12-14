"""Build a vLLM model dir for V4.1-1017 = original dense/Engram/DSpark tensors (REAP192 checkpoint, symlinked) + full 384-expert router
and IQ-quantized routed experts read in place from the GSQ-RCO GGUF (manifest, no copy).

Output dir (default /opt/deepseek-v41/model-storage/models/DeepSeek-V4.1-Flash-1017-IQ2XS-hybrid):
  *.safetensors           symlinks to the REAP192 shards (their routed-expert and router tensors are filtered out at load by the kp_iq hook)
  kp-iq-router.safetensors  layers.N.ffn.gate.{weight,bias,bias_vl} for all 384 experts (bf16 / f32, exact from the GGUF)
  model.safetensors.index.json  REAP weight_map minus routed experts/router, plus the router file
  config.json             REAP config with n_routed_experts=384 and "kp_iq" block
  kp_iq_manifest.json     per (layer, w1|w3|w2): gguf file, data_offset, n_bytes, ggml type, [E, out_rows, row_bytes], in_features
Usage: venv/bin/python -I make_iq_model.py [out_dir]
"""
import glob, json, os, re, sys
import numpy as np
from gguf import GGUFReader

REAP = '/opt/deepseek-v41/model-storage/models/DeepSeek-V4.1-Flash-1017-REAP192-assembled'
GG = sorted(glob.glob('/opt/deepseek-v41/cold-storage/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS/*IQ2_XS-0000[1-5]-of-00006.gguf'))
OUT = sys.argv[1] if len(sys.argv) > 1 else '/opt/deepseek-v41/model-storage/models/DeepSeek-V4.1-Flash-1017-IQ2XS-hybrid'
PROJ = {'ffn_gate_exps': 'w1', 'ffn_up_exps': 'w3', 'ffn_down_exps': 'w2'}
os.makedirs(OUT, exist_ok=True)

manifest, router = {}, {}
for p in GG:
    r = GGUFReader(p, 'r')
    for t in r.tensors:
        m = re.match(r'blk\.(\d+)\.(\w+)\.(weight|bias)$', t.name)
        if not m:
            continue
        L, kind = int(m.group(1)), m.group(2)
        if kind in PROJ:
            ne = [int(x) for x in t.shape]            # ggml order: [in, out, E]
            manifest[f'{L}.{PROJ[kind]}'] = dict(file=p, data_offset=int(t.data_offset), n_bytes=int(t.n_bytes),
                                                 ggml_type=t.tensor_type.name, ggml_type_id=int(t.tensor_type.value),
                                                 shape=list(t.data.shape), in_features=ne[0], out_features=ne[1], n_experts=ne[2])
        elif kind == 'ffn_gate_inp':
            assert t.tensor_type.name == 'BF16', t.tensor_type
            router[f'layers.{L}.ffn.gate.weight'] = np.ascontiguousarray(t.data.view(np.uint16).reshape(int(t.shape[1]), int(t.shape[0])))
        elif kind == 'exp_probs_b':
            router[f'layers.{L}.ffn.gate.bias'] = np.ascontiguousarray(t.data.astype(np.float32))
        elif kind == 'exp_probs_b_vl':
            router[f'layers.{L}.ffn.gate.bias_vl'] = np.ascontiguousarray(t.data.astype(np.float32))

n_layers = 40
for L in range(n_layers):
    for w in ('w1', 'w3', 'w2'):
        assert f'{L}.{w}' in manifest, f'missing experts {L}.{w}'
    for k in ('weight', 'bias', 'bias_vl'):
        assert f'layers.{L}.ffn.gate.{k}' in router, f'missing router {L} {k}'

# minimal safetensors writer (router bf16 is carried as uint16 bits; numpy has no bf16)
def write_st(path, tensors):
    hdr, off, blobs = {}, 0, []
    for k in sorted(tensors):
        a = tensors[k]; dt = 'BF16' if a.dtype == np.uint16 else {np.dtype('float32'): 'F32'}[a.dtype]
        b = a.tobytes(); hdr[k] = dict(dtype=dt, shape=list(a.shape), data_offsets=[off, off + len(b)]); off += len(b); blobs.append(b)
    hb = json.dumps(hdr, separators=(',', ':')).encode(); hb += b' ' * ((8 - len(hb) % 8) % 8)
    with open(path, 'wb') as f:
        f.write(len(hb).to_bytes(8, 'little')); f.write(hb)
        for b in blobs: f.write(b)
write_st(os.path.join(OUT, 'kp-iq-router.safetensors'), router)

ix = json.load(open(os.path.join(REAP, 'model.safetensors.index.json')))
wm = {k: v for k, v in ix['weight_map'].items()
      if not (re.match(r'layers\.\d+\.ffn\.experts\.', k) or re.match(r'layers\.\d+\.ffn\.gate\.', k))}
for k in router:
    wm[k] = 'kp-iq-router.safetensors'
for f in sorted(set(ix['weight_map'].values())):
    dst = os.path.join(OUT, f)
    if not os.path.lexists(dst):
        os.symlink(os.path.realpath(os.path.join(REAP, f)), dst)
json.dump(dict(metadata=ix.get('metadata', {}), weight_map=wm), open(os.path.join(OUT, 'model.safetensors.index.json'), 'w'), indent=1)

cfg = json.load(open(os.path.join(REAP, 'config.json')))
tc = cfg.get('text_config', cfg)
tc['n_routed_experts'] = 384
cfg['kp_iq'] = dict(manifest='kp_iq_manifest.json', source='ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF IQ2_XS',
                    note='routed experts from GGUF (IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS mix); dense/Engram/DSpark original precision from REAP192 ckpt')
json.dump(cfg, open(os.path.join(OUT, 'config.json'), 'w'), indent=1)
for f in os.listdir(REAP):
    if f.endswith(('.json', '.jinja', '.py', '.txt', '.model')) and f not in ('config.json', 'model.safetensors.index.json'):
        dst = os.path.join(OUT, f)
        if not os.path.lexists(dst):
            os.symlink(os.path.realpath(os.path.join(REAP, f)), dst)
json.dump(manifest, open(os.path.join(OUT, 'kp_iq_manifest.json'), 'w'), indent=1)
types = {}
for v in manifest.values():
    types[v['ggml_type']] = types.get(v['ggml_type'], 0) + 1
print('OK', OUT, 'expert tensors', len(manifest), types, 'router tensors', len(router), 'weight_map', len(wm))
