"""Unqualified O1 model-only adapter; importing this module performs no GPU work.

The sealed loader/kernel are never edited. Installation is explicit and gated to
an isolated campaign process. OFF delegates to the captured original function.
ON intentionally returns None: scratch is private, not a stable diagnostic result.
Only the frozen model helper (which ignores the loader return) is supported.

No event, GPU synchronization, graph capture, cross-stream reuse, runtime pool
eviction, arithmetic change or large-prefill buffer retention is introduced.
"""
from dataclasses import dataclass
from functools import lru_cache
import importlib
import os
from pathlib import Path
import sys
import threading

FLAG = 'DSV4_SPLITK_O1_WORKSPACE_REUSE'
DEFAULT_POOL_BYTES = 6 * 1024**2
MAX_POOL_BYTES = 8 * 1024**2
MAX_CACHED_DEVICES = 4
DEFAULT_WORKSPACE_CAP = 1536 * 1024**2


@lru_cache(maxsize=32)
def workspace_shape(k, sorted_capacity, block_m, columns):
    """Only immutable shape integers are cached, never tensor/route contents."""
    if any(type(v) is not int for v in (k, sorted_capacity, block_m, columns)):
        raise ValueError('Geometry requires integer dimensions')
    if k <= 256 or k % 128 or k > 2**31-1 or block_m not in (1,2,4,8):
        raise ValueError('Unsupported frozen split-K geometry')
    chunks = (k+255)//256
    slots = sorted_capacity//block_m*block_m
    if sorted_capacity <= 0 or slots <= 0 or chunks > 65535 or columns <= 0 or columns % 8 or columns > 2**31-1:
        raise ValueError('Invalid aligned workspace capacity')
    return chunks, slots, columns


@dataclass
class _Entry:
    storage: object
    stream_owner: object
    stream_id: int


class WorkspacePool:
    """Fixed-size, first-stream-pinned scratch with process-local submission lock.

    A lock spans allocation, view construction AND submission of BOTH frozen GPU
    kernels. Later work on that same stream is ordered behind the earlier reduce.
    Different streams get fresh temporary storage, never this pooled allocation.
    Entries keep stream owners alive; no dynamic growth/eviction or exposed views.
    Errors poison the instance instead of reusing potentially in-flight scratch.
    """
    def __init__(self, pool_bytes=DEFAULT_POOL_BYTES, max_devices=MAX_CACHED_DEVICES):
        if type(pool_bytes) is not int or not 0 < pool_bytes <= MAX_POOL_BYTES or pool_bytes % 4:
            raise ValueError('Pool must be positive, FP32-aligned and at most8MiB/device')
        if type(max_devices) is not int or not 0 < max_devices <= MAX_CACHED_DEVICES:
            raise ValueError('At most four cached devices are supported')
        self.pool_bytes = pool_bytes
        self.max_devices = max_devices
        self._pid = os.getpid()
        self._lock = threading.RLock()
        self._entries = {}
        self._busy = False
        self._poisoned = False
        self._stats = dict(cached_allocations=0, pooled_calls=0, temporary_calls=0)

    def _check_pid(self):
        # Check before acquiring an inherited mutex: never use GPU state after fork.
        if os.getpid() != self._pid:
            raise RuntimeError('O1 pool cannot be inherited across fork')

    def execute(self, backend, device, stream_id, stream_owner, shape, workspace_cap, submit, cacheable=True):
        self._check_pid()
        if len(shape) != 3 or any(type(v) is not int or v <= 0 for v in shape):
            raise ValueError('Workspace requires three positive integer dimensions')
        if type(workspace_cap) is not int:
            raise ValueError('Workspace byte cap must be an integer')
        required = shape[0]*shape[1]*shape[2]*4
        if workspace_cap <= 0 or required > workspace_cap:
            raise RuntimeError('Prototype workspace cap exceeded; no silent reference fallback')
        with self._lock:
            if self._poisoned or self._busy:
                raise RuntimeError('O1 pool poisoned or reentrant submission refused')
            self._busy = True
            try:
                entry = self._entries.get(device)
                eligible = cacheable and required <= self.pool_bytes <= workspace_cap
                if entry is None and eligible and len(self._entries) < self.max_devices:
                    entry = _Entry(backend.allocate((self.pool_bytes//4,)), stream_owner, stream_id)
                    self._entries[device] = entry
                    self._stats['cached_allocations'] += 1
                if entry is not None and eligible and entry.stream_id == stream_id and entry.stream_owner is stream_owner:
                    workspace = backend.view(entry.storage, shape)
                    self._stats['pooled_calls'] += 1
                else:
                    workspace = backend.allocate(shape)
                    self._stats['temporary_calls'] += 1
                submit(workspace)
                # Never return scratch: retaining it/aliases would invalidate reuse.
            except BaseException:
                self._poisoned = True
                raise
            finally:
                self._busy = False

    def snapshot(self):
        self._check_pid()
        with self._lock:
            return dict(self._stats, poisoned=self._poisoned,
                        cached_devices=len(self._entries),
                        retained_bytes=len(self._entries)*self.pool_bytes,
                        maximum_retained_bytes=self.max_devices*self.pool_bytes)


class _TorchBackend:
    def __init__(self, torch, device):
        self.torch, self.device = torch, device

    def allocate(self, shape):
        return self.torch.empty(shape, dtype=self.torch.float32, device=self.device)

    def view(self, storage, shape):
        elements = shape[0]*shape[1]*shape[2]
        return storage.narrow(0,0,elements).view(shape)


class ModelAdapter:
    """Private model-call replacement, NOT the diagnostic loader's return-value API."""
    def __init__(self, baseline, torch_provider, pool=None):
        self.baseline = baseline
        self.original_ordered = baseline.ordered
        self.torch_provider = torch_provider
        self.pool = pool if pool is not None else WorkspacePool()
        self._pins = {}
        self._pins_lock = threading.Lock()

    def _default_owner(self, torch, device, stream):
        # External/custom handles can be destroyed/recycled. Cache ONLY the
        # framework-owned default stream, pinned to its first host Thread object
        # (not a recyclable thread ident). Wrappers may be recreated each call;
        # keep the original default wrapper and reuse that stable owner token.
        default = torch.cuda.default_stream(device)
        if int(default.cuda_stream) != int(stream.cuda_stream):
            return None
        thread = threading.current_thread()
        with self._pins_lock:
            pin = self._pins.get(device.index)
            if pin is None and len(self._pins) < self.pool.max_devices:
                pin = (thread,default)
                self._pins[device.index] = pin
            if pin is not None and pin[0] is thread and int(pin[1].cuda_stream)==int(default.cuda_stream):
                return pin[1]
            return None

    def ordered(self, a, a_scales, output, weights, scales, sorted_ids,
                expert_ids, padded_count, topk, block_m):
        args = (a,a_scales,output,weights,scales,sorted_ids,expert_ids,padded_count,topk,block_m)
        if os.environ.get(FLAG) != '1':
            return self.original_ordered(*args)
        if os.environ.get('VLLM_DSV4_MOE_DETERMINISTIC_SPLITK') != '1' or os.environ.get('VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK') != '1':
            raise RuntimeError('O1 requires frozen deterministic split-K and K-chunk selectors')
        self.pool._check_pid()
        # Preserve the frozen loader's live path/hash identity checks on EACH call.
        self.baseline.load_library()
        torch = self.torch_provider()
        if not output.is_cuda or output.device.index is None:
            raise RuntimeError('O1 requires an explicit HIP device index')
        with torch.cuda.device(output.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('O1 is eager-only; graph capture is not qualified')
            stream = torch.cuda.current_stream(output.device)
            owner = self._default_owner(torch,output.device,stream)
            shape = workspace_shape(a.shape[1], sorted_ids.numel(), block_m, output.shape[1])
            cap = int(os.environ.get('DSV4_SPLITK_WORKSPACE_BYTE_CAP', DEFAULT_WORKSPACE_CAP))
            backend = _TorchBackend(torch, output.device)
            def submit(workspace):
                torch.ops.dsv4_splitk_prototype.ordered(
                    a,a_scales,output,weights,scales,sorted_ids,expert_ids,
                    padded_count,workspace,topk,block_m)
            self.pool.execute(backend, output.device.index, int(stream.cuda_stream),
                              owner if owner is not None else stream, shape, cap,
                              submit, cacheable=owner is not None)


def model_only_entrypoint(adapter, allowed_code):
    """Guard accidental diagnostic ABI misuse, not an adversarial security gate."""
    def ordered(*args):
        if sys._getframe(1).f_code is not allowed_code:
            raise RuntimeError('O1 model-only adapter refuses diagnostic/external callers; returned partial tensors require the original loader in a separate process')
        if os.environ.get(FLAG) != '1':
            raise RuntimeError('Installed O1 selector changed; use a fresh baseline process')
        return adapter.ordered(*args)
    return ordered


_installed = None


def install_isolated():
    """No automatic hook. Future isolated manifests must explicitly opt in.

    Do not install in Stage B diagnostics that expect returned partial tensors.
    A fresh process is required to undo installation or reset poisoned GPU state.
    """
    global _installed
    required = {FLAG:'1', 'CAMPAIGN_OWNED_RUNNER':'1',
                'DSV4_SPLITK_O1_ALLOW_INSTALL':'isolated-model-qualification',
                'VLLM_DSV4_MOE_DETERMINISTIC_SPLITK':'1',
                'VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK':'1'}
    if any(os.environ.get(k)!=v for k,v in required.items()):
        raise RuntimeError('O1 install refused outside explicit isolated qualification')
    if _installed is not None:
        if _installed.baseline.ordered is not _installed.entrypoint:
            raise RuntimeError('Installed O1 dispatch identity changed')
        return _installed
    import dsv4_splitk_loader as baseline
    helper = importlib.import_module('vllm.model_executor.layers.fused_moe.experts.rdna2_mxfp4_moe')._mxfp4_fp8_gemm_deterministic
    expected = Path(__file__).resolve().parent/'runtime/vllm/model_executor/layers/fused_moe/experts/rdna2_mxfp4_moe.py'
    if Path(helper.__code__.co_filename).resolve() != expected:
        raise RuntimeError('O1 install requires the frozen isolated model helper')
    def torch_provider():
        import torch
        return torch
    adapter = ModelAdapter(baseline, torch_provider)
    adapter.entrypoint = model_only_entrypoint(adapter,helper.__code__)
    baseline.ordered = adapter.entrypoint
    _installed = adapter
    return adapter
