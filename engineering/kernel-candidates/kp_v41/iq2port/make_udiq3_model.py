"""Build the local V4.1 UD-IQ3_XXS hybrid model dir (2026-12-02): same dense/DSpark/Engram files as V41-IQ2XS-hybrid-local
(hard links on bughunt-ssd SATA, Engram stays on NVMe), routed experts + router from the unsloth UD-IQ3_XXS GGUF shards 1-6
(read in place via kp_iq_manifest.json). Experts are a per-tensor mix: MXFP4, Q3_K, IQ3_XXS, IQ3_S, IQ2_S/XS/XXS (needs kp_iq k24).
Usage: iq2port/venv/bin/python -I make_udiq3_model.py [out_dir]"""
import glob, json, os, re, shutil, sys
import numpy as np
from gguf import GGUFReader

BASE = '/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local'
GG = sorted(glob.glob('/opt/deepseek-v41/model-storage/models/V41-UD-IQ3_XXS-gguf/*UD-IQ3_XXS-0000[1-6]-of-00007.gguf'))
OUT = sys.argv[1] if len(sys.argv) > 1 else '/opt/deepseek-v41/model-storage/models/V41-UDIQ3XXS-hybrid-local'
PROJ = {'ffn_gate_exps': 'w1', 'ffn_up_exps': 'w3', 'ffn_down_exps': 'w2'}
SUPPORTED = {'IQ2_XXS', 'IQ2_XS', 'IQ2_S', 'IQ3_XXS', 'IQ3_S', 'Q3_K', 'MXFP4'}
assert len(GG) == 6, GG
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
            assert t.tensor_type.name in SUPPORTED, (t.name, t.tensor_type.name)
            ne = [int(x) for x in t.shape]
            manifest[f'{L}.{PROJ[kind]}'] = dict(file=p, data_offset=int(t.data_offset), n_bytes=int(t.n_bytes),
                                                 ggml_type=t.tensor_type.name, ggml_type_id=int(t.tensor_type.value),
                                                 shape=list(t.data.shape), in_features=ne[0], out_features=ne[1], n_experts=ne[2])
        elif kind == 'ffn_gate_inp':
            if t.tensor_type.name == 'BF16':
                router[f'layers.{L}.ffn.gate.weight'] = np.ascontiguousarray(t.data.view(np.uint16).reshape(int(t.shape[1]), int(t.shape[0])))
            elif t.tensor_type.name == 'F32':
                router[f'layers.{L}.ffn.gate.weight'] = np.ascontiguousarray(t.data.astype(np.float32).reshape(int(t.shape[1]), int(t.shape[0])))
            else:
                raise SystemExit('router %s type %s not supported' % (t.name, t.tensor_type.name))
        elif kind == 'exp_probs_b':
            router[f'layers.{L}.ffn.gate.bias'] = np.ascontiguousarray(t.data.astype(np.float32))
        elif kind == 'exp_probs_b_vl':
            router[f'layers.{L}.ffn.gate.bias_vl'] = np.ascontiguousarray(t.data.astype(np.float32))
for L in range(40):
    for w in ('w1', 'w3', 'w2'):
        assert f'{L}.{w}' in manifest, f'missing experts {L}.{w}'
    for k in ('weight', 'bias', 'bias_vl'):
        assert f'layers.{L}.ffn.gate.{k}' in router, f'missing router {L} {k}'


def write_st(path, tensors):
    hdr, off, blobs = {}, 0, []
    for k in sorted(tensors):
        a = tensors[k]; dt = 'BF16' if a.dtype == np.uint16 else {np.dtype('float32'): 'F32'}[a.dtype]
        b = a.tobytes(); hdr[k] = dict(dtype=dt, shape=list(a.shape), data_offsets=[off, off + len(b)]); off += len(b); blobs.append(b)
    hb = json.dumps(hdr, separators=(',', ':')).encode(); hb += b' ' * ((8 - len(hb) % 8) % 8)
    with open(path, 'wb') as f:
        f.write(len(hb).to_bytes(8, 'little')); f.write(hb)
        for b in blobs: f.write(b)


# the unsloth router is F32 but every value is an exact bf16 upcast, identical to V41-IQ2XS-hybrid-local's bf16 router
# (checked 2026-12-02: 120/120 tensors bit-equal) -> reuse that file (same dtype as the qualified model)
os.link(os.path.join(BASE, 'kp-iq-router.safetensors'), os.path.join(OUT, 'kp-iq-router.safetensors'))
for f in os.listdir(BASE):
    src, dst = os.path.join(BASE, f), os.path.join(OUT, f)
    if f in ('kp_iq_manifest.json', 'kp-iq-router.safetensors') or os.path.lexists(dst):
        continue
    if os.path.islink(src):
        os.symlink(os.readlink(src), dst)
    elif f.endswith('.safetensors'):
        os.link(src, dst)                     # same SATA filesystem: no extra space
    else:
        shutil.copy2(src, dst)
cfg = json.load(open(os.path.join(BASE, 'config.json')))
cfg['kp_iq'] = dict(manifest='kp_iq_manifest.json', source='unsloth/DeepSeek-V4.1-Flash-1017-GGUF UD-IQ3_XXS (shards 1-6)',
                    note='routed experts + router from GGUF (MXFP4/Q3_K/IQ3_XXS/IQ3_S/IQ2_* mix); dense/DSpark as V41-IQ2XS-hybrid-local; Engram IQ4_NL on NVMe')
json.dump(cfg, open(os.path.join(OUT, 'config.json'), 'w'), indent=1)
json.dump(manifest, open(os.path.join(OUT, 'kp_iq_manifest.json'), 'w'), indent=1)
types, gb = {}, {}
for v in manifest.values():
    types[v['ggml_type']] = types.get(v['ggml_type'], 0) + 1; gb[v['ggml_type']] = gb.get(v['ggml_type'], 0) + v['n_bytes'] / 1e9
print('OK', OUT, 'expert tensors', len(manifest), types, {k: round(x, 1) for k, x in gb.items()}, 'router', len(router),
      'router dtype', sorted({a.dtype.name for a in router.values()}))
