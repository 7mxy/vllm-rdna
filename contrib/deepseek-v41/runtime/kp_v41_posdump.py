"""Per-position bit hashes of every submodule output in every decoder layer (DSV4_KP_POSDUMP=<dir>), TP rank 0 only.
Debug tool for superchunk prefill: run the same prompt with 1024-token steps and with superchunk steps, then
posdump_compare.py finds the first module (execution order) whose output bits differ at any absolute position.
Only steps with >= DSV4_KP_POSDUMP_MIN_ROWS (256) rows, never during graph capture. A request = steps from position 0 on.
Writes <dir>/s{seq:02d}-st{step:04d}-L{layer:02d}.pt: {'pos': int64[N], 'h': {key: int64[N]}, 'order': [keys]}."""
import os, sys
import torch

D = os.environ.get('DSV4_KP_POSDUMP')
MINR = int(os.environ.get('DSV4_KP_POSDUMP_MIN_ROWS', '256'))
MAXSEQ = int(os.environ.get('DSV4_KP_POSDUMP_SEQS', '1'))     # dump only the first N requests (then hooks idle)
_S = {'seq': -1, 'step': 0, 'cur': None, 'coef': {}, 'hooked': set(), 'files': 0}


def _log(m):
    sys.stderr.write('[kp-v41-posdump] %s\n' % m); sys.stderr.flush()


def _hash_rows(t, n):
    """int64[n] hash of the raw bits of each row (dim 0) of t."""
    t = t.detach()
    if not t.is_contiguous():
        t = t.contiguous()
    nb = t.numel() * t.element_size() // n
    if nb % 4 == 0:
        b = t.view(-1).view(torch.uint8).view(n, nb).view(torch.int32)
    else:
        b = t.view(-1).view(torch.uint8).view(n, nb).view(torch.int16) if nb % 2 == 0 else t.view(-1).view(torch.uint8).view(n, nb)
    d = b.shape[1]
    c = _S['coef'].get((d, b.device))
    if c is None:
        g = torch.Generator().manual_seed(1234 + d)
        c = _S['coef'][(d, b.device)] = (torch.randint(1, 2 ** 62, (d,), generator=g, dtype=torch.int64) | 1).to(b.device)
    out = torch.empty(n, dtype=torch.int64, device=b.device)
    for i in range(0, n, 512):
        out[i:i + 512] = (b[i:i + 512].to(torch.int64) * c).sum(1)
    return out


def _rec(key, outs):
    cur = _S['cur']
    if cur is None:
        return
    n = cur['n']
    j = 0
    for t in (outs if isinstance(outs, (tuple, list)) else (outs,)):
        if (key == 'attn.indexer.indexer_op' and isinstance(t, torch.Tensor)
                and t.dim() >= 1 and t.shape[0] > n):
            # The indexer returns its entire persistent buffer. Only the
            # first n query rows belong to this forward.
            t = t[:n]
        if isinstance(t, torch.Tensor) and t.dim() >= 1 and t.shape[0] == n and t.numel() > 0:
            k = '%s#%d' % (key, j)
            c = cur['cnt'].get(k, 0); cur['cnt'][k] = c + 1
            k = '%s@%d' % (k, c)
            cur['h'][k] = _hash_rows(t, n).cpu(); cur['order'].append(k)
        j += 1


def install(mod):
    if not D:
        return
    os.makedirs(D, exist_ok=True)
    cls = mod.DeepseekV4DecoderLayer
    orig = cls.forward
    oinit = cls.__init__

    def __init__(self, vllm_config, prefix, *a, **k):
        oinit(self, vllm_config, prefix, *a, **k)
        try:
            from vllm.model_executor.models.utils import extract_layer_index
            self._kp_li = extract_layer_index(prefix)
        except Exception as e:
            _log('layer index from %r failed: %r' % (prefix, e)); self._kp_li = -1
    cls.__init__ = __init__

    def hook_layer(layer):
        if id(layer) in _S['hooked']:
            return
        _S['hooked'].add(id(layer))
        for name, m in layer.named_modules():
            if m is layer:
                continue
            m.register_forward_hook(lambda mm, inp, out, _n=name: _rec(_n, out))

    def forward(self, x, positions, input_ids, *a, **k):
        n = positions.shape[0]
        active = False
        try:
            if n >= MINR and not torch.cuda.is_current_stream_capturing() and input_ids is not None:
                from vllm.distributed import get_tensor_model_parallel_rank
                active = get_tensor_model_parallel_rank() == 0
        except Exception:
            active = False
        if not active:
            return orig(self, x, positions, input_ids, *a, **k)
        li = getattr(self, '_kp_li', -1)
        if li == 0:
            p0 = int(positions[0].item())
            if p0 == 0 and int((input_ids[:16] != 0).sum().item()) >= 8:     # a real request (not a dummy/profile run)
                _S['seq'] += 1
            _S['step'] += 1
            _S['on'] = 0 <= _S['seq'] < MAXSEQ
        if not _S.get('on'):
            return orig(self, x, positions, input_ids, *a, **k)
        hook_layer(self)
        _S['cur'] = {'n': n, 'h': {}, 'order': [], 'cnt': {}}
        _rec('IN.x', x)
        try:
            out = orig(self, x, positions, input_ids, *a, **k)
            _rec('OUT', out)
        finally:
            cur, _S['cur'] = _S['cur'], None
        torch.save({'pos': positions.detach().long().cpu(), 'h': cur['h'], 'order': cur['order'], 'layer': li, 'n': n},
                   os.path.join(D, 's%02d-st%04d-L%02d.pt' % (_S['seq'], _S['step'], li)))
        _S['files'] += 1
        if _S['files'] in (1, 100) or _S['files'] % 1000 == 0:
            _log('files %d (seq %d step %d layer %d n %d keys %d)' % (_S['files'], _S['seq'], _S['step'], li, n, len(cur['order'])))
        return out
    cls.forward = forward
    _log('installed -> %s (min rows %d)' % (D, MINR))
