"""V4.1 Engram from the GGUF IQ4_NL table, pinned in host RAM and read zero-copy by a GPU kernel (arm-only, DSV4_KP_ENGRAM_IQ4=<gguf>).

Replaces the page-cache backend (kp_v41_engram_pc), whose per-step D2H of the hash ids serialised CPU and GPU (~130 ms/lookup wait).
DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf holds one tensor per_layer_token_embd [256, 768022850]: layer 1 rows at 0, layer 14 rows at
384006168 (verified 2026-11-21: cos 0.997 vs the fp8 tables, wrong offsets give ~0). Each rank pins only its vocab slice (~27.6 GB) via the
pinpool and kp_iq.engram_iq4 dequantizes rows straight into the lookup output (no host sync, graph-capturable). Lossy vs fp8 (4-bit),
same table llama.cpp serves. Env: DSV4_KP_ENGRAM_IQ4=<path to the .gguf>, DSV4_KP_IQ_LIB (kp_iq build with engram_iq4)."""
import os, re, sys, time
import torch

_ST = {'installed': False, 'tensor': None}
_LAYER_OFF = {384006168: 0, 384016682: 384006168}      # num_embeddings -> first GGUF row of that layer
RB = 144


def _log(m):
    sys.stderr.write('[kp-v41-engram-iq4] %s\n' % m); sys.stderr.flush()


def _tensor():
    if _ST['tensor'] is None:
        sys.path.append('/opt/deepseek-v41/kernels/kp_v41/iq2port/venv/lib/python3.12/site-packages')
        from gguf import GGUFReader
        r = GGUFReader(os.environ['DSV4_KP_ENGRAM_IQ4'], 'r')
        t = r.tensors[0]
        assert t.tensor_type.name == 'IQ4_NL' and int(t.shape[0]) == 256, (t.name, t.tensor_type, t.shape)
        _ST['tensor'] = (os.environ['DSV4_KP_ENGRAM_IQ4'], int(t.data_offset), int(t.shape[1]))
    return _ST['tensor']


def install():
    if _ST['installed']:
        return
    torch.ops.load_library(os.environ['DSV4_KP_IQ_LIB'])
    from vllm.model_executor.model_loader import weight_utils as wu
    from vllm.models.deepseek_v41.common import engram as ce
    if os.environ.get('DSV4_KP_VLLM034') == '1':
        ne = ce   # 0.34: ParallelEngramEmbedding lives in common.engram (nvidia.engram removed)
    else:
        from vllm.models.deepseek_v41.nvidia import engram as ne
    from kp_v41_pinpool import host_like
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    rx = re.compile(r'engram\.embed(_tokens)?\.(weight|scale|weight_scale|weight_scale_inv)$')
    orig_skip = wu.should_skip_weight

    def should_skip_weight(name, *a, **k):
        return True if rx.search(name) else orig_skip(name, *a, **k)
    wu.should_skip_weight = should_skip_weight

    def _allocate_weights(self):
        path, off, nrows = _tensor()
        base = _LAYER_OFF[self.num_embeddings]
        lo, hi = int(self.vocab_start_idx), int(min(self.vocab_end_idx, self.num_embeddings))
        n = hi - lo
        t0 = time.time()
        host = host_like(torch.empty(n, RB, dtype=torch.uint8))
        mv = memoryview(host.numpy()).cast('B')
        with open(path, 'rb', buffering=0) as f:
            f.seek(off + (base + lo) * RB)
            done, total, chunk = 0, n * RB, 1 << 28
            while done < total:
                k = f.readinto(mv[done:done + min(chunk, total - done)])
                assert k, 'short read'
                done += k
        self._kp_iq4 = get_accelerator_view_from_cpu_tensor(host); self._kp_iq4._kp_host = host
        _log('rows [%d,%d) of table %d (+%d) pinned: %.1f GB in %.0f s' % (lo, hi, self.num_embeddings, base, n * RB / 1e9, time.time() - t0))
        return (torch.zeros(1, self.dim, dtype=torch.float8_e4m3fn, device='cpu'),
                torch.zeros(1, self.dim // self.block_size, dtype=torch.uint8, device='cpu'))
    ne.ParallelEngramEmbedding._allocate_weights = _allocate_weights
    base_lookup = ce.ParallelEngramEmbedding.lookup

    def lookup(self, indices, out, background=False):
        tab = getattr(self, '_kp_iq4', None)
        if tab is None:
            return base_lookup(self, indices, out, background)
        if indices.shape[0] == 0:
            return
        torch.ops.kp_iq.engram_iq4(indices, tab, out, int(self.vocab_start_idx), int(self.vocab_end_idx), int(self.head_start),
                                    int(self.part_n_hash_cols), int(self.n_hash_cols))
    ne.ParallelEngramEmbedding.lookup = lookup
    if os.environ.get('DSV4_KP_ENGRAM_NVME') == '1' and os.environ.get('DSV4_KP_ENGRAM_NVME_ASYNC') == '1':
        import kp_v41_engram_async                         # overlapped, graph-capturable NVMe rows (k23 eng_signal/eng_wait)
        kp_v41_engram_async.install(ne, ce, _tensor, _LAYER_OFF)
    elif os.environ.get('DSV4_KP_ENGRAM_NVME') == '1':    # on-demand rows from NVMe instead of the pinned slice
        import kp_v41_engram_nvme
        kp_v41_engram_nvme.install(ne, ce, _tensor, _LAYER_OFF)
    _ST['installed'] = True
    _log('installed (%s)' % os.environ['DSV4_KP_ENGRAM_IQ4'])
