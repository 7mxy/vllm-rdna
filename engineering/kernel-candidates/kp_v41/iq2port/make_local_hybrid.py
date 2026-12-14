"""Build a fully-local IQ2_XS hybrid model dir (2026-11-21, project owner: nothing loads from the NAS).
- kp-dense.safetensors (NVMe): every non-Engram tensor the hybrid index takes from REAP192 shards (dense, shared experts, mtp/DSpark,
  vision stubs), byte-copied with the same dtype/shape.
- kp-iq-router.safetensors: copied from the existing hybrid dir.
- Engram shards: symlinks to /opt/deepseek-v41/archive/dsv41-engram (NVMe).
- kp_iq_manifest.json: GGUF paths rewritten to the local copies (SATA shards 2-4, NVMe shards 1/5).
- small files (config/tokenizer/templates): copied (not symlinked to coldstorage).
Usage: python3 -I make_local_hybrid.py <out_dir_on_nvme>"""
import json, os, shutil, struct, sys
SRC = '/opt/deepseek-v41/model-storage/models/DeepSeek-V4.1-Flash-1017-IQ2XS-hybrid'
OUT = sys.argv[1]
SATA = '/opt/deepseek-v41/model-storage/models/V41-IQ2XS-gguf-local'; NVME = '/opt/deepseek-v41/archive/models-local/V41-IQ2XS-gguf-local'
ENG = '/opt/deepseek-v41/archive/dsv41-engram'
os.makedirs(OUT, exist_ok=True)
ix = json.load(open(os.path.join(SRC, 'model.safetensors.index.json')))
wm = ix['weight_map']
hdrs = {}
def hdr(f):
    if f not in hdrs:
        p = os.path.realpath(os.path.join(SRC, f)); b = open(p, 'rb'); n = struct.unpack('<Q', b.read(8))[0]
        hdrs[f] = (p, n, json.loads(b.read(n)))
    return hdrs[f]
dense = [k for k, f in wm.items() if f != 'kp-iq-router.safetensors' and 'engram.embed' not in k]
# header for the new file
meta, off = {}, 0
for k in sorted(dense):
    p, n, h = hdr(wm[k]); t = h[k]; sz = t['data_offsets'][1] - t['data_offsets'][0]
    meta[k] = dict(dtype=t['dtype'], shape=t['shape'], data_offsets=[off, off + sz]); off += sz
hb = json.dumps(meta, separators=(',', ':')).encode(); hb += b' ' * ((8 - len(hb) % 8) % 8)
dst = os.path.join(OUT, 'kp-dense.safetensors')
with open(dst + '.tmp', 'wb') as o:
    o.write(len(hb).to_bytes(8, 'little')); o.write(hb)
    for k in sorted(dense):
        p, n, h = hdr(wm[k]); a, b = h[k]['data_offsets']
        with open(p, 'rb') as fi:
            fi.seek(8 + n + a); o.write(fi.read(b - a))
os.replace(dst + '.tmp', dst)
print('dense tensors', len(dense), 'GB', round(off / 1e9, 2))
shutil.copy2(os.path.join(SRC, 'kp-iq-router.safetensors'), os.path.join(OUT, 'kp-iq-router.safetensors'))
nwm = {}
for k, f in wm.items():
    if f == 'kp-iq-router.safetensors':
        nwm[k] = f
    elif 'engram.embed' in k:
        nwm[k] = f
        if not os.path.lexists(os.path.join(OUT, f)):
            os.symlink(os.path.join(ENG, f), os.path.join(OUT, f))
    else:
        nwm[k] = 'kp-dense.safetensors'
json.dump(dict(metadata=ix.get('metadata', {}), weight_map=nwm), open(os.path.join(OUT, 'model.safetensors.index.json'), 'w'), indent=1)
man = json.load(open(os.path.join(SRC, 'kp_iq_manifest.json')))
for v in man.values():
    b = os.path.basename(v['file'])
    loc = os.path.join(SATA, b) if any(f'-0000{i}-of' in b for i in (2, 3, 4)) else os.path.join(NVME, b)
    assert os.path.getsize(loc) == os.path.getsize(v['file']), ('local copy incomplete', loc)
    v['file'] = loc
json.dump(man, open(os.path.join(OUT, 'kp_iq_manifest.json'), 'w'), indent=1)
for f in os.listdir(SRC):
    if f.endswith(('.json', '.jinja', '.py', '.txt', '.model')) and f not in ('model.safetensors.index.json', 'kp_iq_manifest.json'):
        shutil.copy2(os.path.realpath(os.path.join(SRC, f)), os.path.join(OUT, f))
for f in os.listdir(OUT):
    p = os.path.join(OUT, f)
    if os.path.islink(p) and '/opt/deepseek-v41/cold-storage' in os.path.realpath(p):
        raise SystemExit('still points at coldstorage: ' + f)
print('OK', OUT)
