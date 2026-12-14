"""Cheap checkpoint identity inventory; deliberately not a payload rehash."""
import hashlib
import json
from pathlib import Path
import struct

MODEL = Path('/opt/deepseek-v41/model-storage/models/DeepSeek-V4-Flash-0731-REAP-K160')
OUT = Path(__file__).parent / 'local-evidence/model-identity.json'


def sha(data):
    return hashlib.sha256(data).hexdigest()


config = json.loads((MODEL / 'config.json').read_text())
report = dict(model=str(MODEL), config_sha256=sha((MODEL / 'config.json').read_bytes()),
    quantization=config['quantization_config'], expert_dtype=config['expert_dtype'],
    layers=config['num_hidden_layers'], experts=config['n_routed_experts'],
    config_draft_block_size=config['dspark_block_size'], payload_rehash=False,
    scope='Same checkpoint path in all sealed launch commands; config/index/tokenizer/header checksums and payload stat identities. Full payload content was NOT rehashed during this campaign.',
    metadata={}, shards=[])
for name in ('model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json'):
    path = MODEL / name
    if path.exists():
        report['metadata'][name] = dict(sha256=sha(path.read_bytes()), bytes=path.stat().st_size)
for path in sorted(MODEL.glob('*.safetensors')):
    with path.open('rb') as stream:
        prefix = stream.read(8)
        header_size = struct.unpack('<Q', prefix)[0]
        assert header_size < 64 * 1024**2
        header = stream.read(header_size)
    stat = path.stat()
    report['shards'].append(dict(name=path.name, header_sha256=sha(prefix + header),
        bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, inode=stat.st_ino,
        tensor_count=len(json.loads(header))))
assert report['shards']
OUT.write_text(json.dumps(report, indent=2))
print(json.dumps(dict(shards=len(report['shards']), config=report['config_sha256'], payload_rehash=False)))
