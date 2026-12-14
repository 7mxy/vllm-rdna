"""Peak-memory breakdown of vLLM's startup profile run (lab only, DSV4_KP_MEMPROF=<dir>).

Wraps GPUModelRunner.profile_run: records the CUDA caching-allocator history (python stacks) during the run, then writes per
rank: <dir>/rank<r>.pickle (torch memory snapshot with trace) and <dir>/rank<r>.json (peak allocated/reserved, mem_get_info).
Offline: memprof_report.py replays the trace to the peak and groups live blocks by their innermost kp_v41/vllm frame.
No effect unless the env var is set."""
import json, os, sys, time


def _log(m):
    sys.stderr.write('[kp-v41-memprof] %s\n' % m); sys.stderr.flush()


def install(mod):
    out = os.environ.get('DSV4_KP_MEMPROF')
    if not out:
        return
    cls = mod.GPUModelRunner
    orig = cls.profile_run

    def profile_run(self, *a, **k):
        import torch
        os.makedirs(out, exist_ok=True)
        r = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        base_alloc = torch.cuda.memory_allocated(); base_res = torch.cuda.memory_reserved()
        torch.cuda.memory._record_memory_history(max_entries=int(os.environ.get('DSV4_KP_MEMPROF_ENTRIES', '400000')), stacks='python')
        t0 = time.time()
        try:
            return orig(self, *a, **k)
        finally:
            torch.cuda.synchronize()
            info = dict(rank=r, seconds=round(time.time() - t0, 1), base_alloc=base_alloc, base_reserved=base_res,
                        peak_alloc=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                        end_alloc=torch.cuda.memory_allocated(), free_total=list(torch.cuda.mem_get_info()))
            try:
                torch.cuda.memory._dump_snapshot(os.path.join(out, 'rank%d.pickle' % r))
            except Exception as e:
                info['dump_error'] = repr(e)
            torch.cuda.memory._record_memory_history(enabled=None)
            json.dump(info, open(os.path.join(out, 'rank%d.json' % r), 'w'), indent=1)
            _log('rank%d profile peak alloc %.2f GiB (base %.2f, +%.2f), peak reserved %.2f GiB' % (
                r, info['peak_alloc'] / 2**30, base_alloc / 2**30, (info['peak_alloc'] - base_alloc) / 2**30, info['peak_reserved'] / 2**30))
    cls.profile_run = profile_run
    _log('installed on GPUModelRunner.profile_run -> %s' % out)
