"""DSpark fine-tune data dump (arm-only, DSV4_KP_DSPARK_DUMP=<dir>).

Wraps DeepseekV41LLMForCausalLM.forward. For every eager prefill forward with >= DSV4_KP_DSPARK_DUMP_MIN rows (default 64) it
saves, on TP rank 0 only, one .npz per forward:
  ids  int32 [T]          input token ids (the batch's flattened rows; run ONE request per forward, c1, no chunk mixing)
  pos  int32 [T]          positions
  aux  float16 [T, 3*H]   the target's aux hidden states for dspark_target_layer_ids (what the drafter's main_proj reads)
  topi int32 [T, K]       our target's top-K next-token ids at every position (K = DSV4_KP_DSPARK_DUMP_TOPK, default 8)
  topv float16 [T, K]     their log-probabilities
All ranks run compute_logits (TP collectives) in row chunks of 256. Needs --no-swa-bounded-replay so the late aux layers exist
for every row (bounded replay keeps only each request's last 128 rows). Stops dumping after DSV4_KP_DSPARK_DUMP_MAX_TOKENS.
"""
import os
import sys
import time

import numpy as np
import torch

_ST = {'n': 0, 'tokens': 0, 't0': None}


def _log(m):
    sys.stderr.write('[kp-v41-dspark-dump] %s\n' % m); sys.stderr.flush()


def install(mod):
    d = os.environ.get('DSV4_KP_DSPARK_DUMP')
    if not d:
        return
    cls = mod.DeepseekV41LLMForCausalLM
    if getattr(cls.forward, '_kp_dump', False):
        return
    orig = cls.forward
    min_rows = int(os.environ.get('DSV4_KP_DSPARK_DUMP_MIN', '64'))
    topk = int(os.environ.get('DSV4_KP_DSPARK_DUMP_TOPK', '8'))
    max_tok = int(os.environ.get('DSV4_KP_DSPARK_DUMP_MAX_TOKENS', str(6_000_000)))
    os.makedirs(d, exist_ok=True)

    def forward(self, input_ids, positions, *a, **k):
        out = orig(self, input_ids, positions, *a, **k)
        if not isinstance(out, tuple) or torch.cuda.is_current_stream_capturing():
            return out
        hidden, aux = out[0], out[1]
        T = hidden.shape[0]
        if T < min_rows or _ST['tokens'] >= max_tok or not aux or bool((input_ids[:T] == 0).all()):   # skip profile/dummy runs
            return out
        from vllm.distributed import get_tensor_model_parallel_rank
        rank0 = get_tensor_model_parallel_rank() == 0
        ti, tv = [], []
        with torch.no_grad():
            for s in range(0, T, 256):
                lg = self.compute_logits(hidden[s:s + 256])
                if lg is None:
                    continue
                lp = torch.log_softmax(lg.float(), dim=-1)
                v, i = lp.topk(topk, dim=-1)
                ti.append(i.int().cpu()); tv.append(v.half().cpu())
        if rank0 and ti:
            auxc = torch.cat([x[:T] for x in aux], dim=-1).half().cpu().numpy()
            if _ST['t0'] is None:
                _ST['t0'] = time.time()
            fn = os.path.join(d, 'f%06d.npz' % _ST['n'])
            np.savez(fn, ids=input_ids[:T].int().cpu().numpy(), pos=positions[:T].int().cpu().numpy(), aux=auxc,
                     topi=torch.cat(ti).numpy(), topv=torch.cat(tv).numpy())
            _ST['n'] += 1; _ST['tokens'] += T
            if _ST['n'] in (1, 10) or _ST['n'] % 100 == 0:
                _log('dumped %d forwards, %d tokens, %.0f tok/s, last %s (aux %s)' % (
                    _ST['n'], _ST['tokens'], _ST['tokens'] / max(1e-9, time.time() - _ST['t0']), fn, auxc.shape))
        else:
            _ST['tokens'] += T
        return out
    forward._kp_dump = True
    cls.forward = forward
    _log('installed -> %s (min rows %d, top-%d, max %d tokens)' % (d, min_rows, topk, max_tok))
