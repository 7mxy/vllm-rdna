"""CPU test of kp_v41_swa_ckpt against vLLM's real _remove_blocks_in_range (fake pool). python3 test_swa_ckpt_cpu.py"""
import os, sys
os.environ['DSV4_KP_SWA_CKPT'] = '2048'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kp_v41_swa_ckpt as C


class Blk:
    def __init__(self, i): self.i = i; self.is_null = False
NULL = Blk(-1); NULL.is_null = True


class Pool:
    def __init__(self): self.freed = []
    def free_blocks(self, bl): self.freed += [b.i for b in bl]


class Fake:
    block_size = 32; window = 128; sliding_window = 128
    def __init__(self, n): self.req_to_blocks = {'r': [Blk(i) for i in range(n)]}; self._null_block = NULL; self.block_pool = Pool()
    def get_num_skipped_tokens(self, t): return max(0, t - self.window + 1)
    def remove_skipped_blocks(self, *a): raise AssertionError("unpatched")
    # copy of vLLM SingleTypeKVCacheManager._remove_blocks_in_range (2026 tree)
    def _remove_blocks_in_range(self, request_id, first_block, last_block):
        if request_id not in self.req_to_blocks or first_block >= last_block: return
        blocks = self.req_to_blocks[request_id]; last_block = min(last_block, len(blocks)); freed = []
        for i in range(last_block - 1, first_block - 1, -1):
            if blocks[i] == self._null_block: break
            freed.append(blocks[i]); blocks[i] = self._null_block
        if freed: self.block_pool.free_blocks(freed)


class Mod: SlidingWindowManager = Fake
C.install(Mod)
f = Fake(800)                                  # 25,600-token prompt (32-token blocks)
for t in range(0, 25600 + 1, 4096):            # 4K prefill steps
    Fake.remove_skipped_blocks(f, 'r', t)
Fake.remove_skipped_blocks(f, 'r', 25600)
alive = [i for i, b in enumerate(f.req_to_blocks['r']) if not b.is_null]
expect_ckpt = sorted(i for k in range(64, 800, 64) for i in (k - 4, k - 3, k - 2, k - 1, k) if i < 25600 // 32 - 4)
tail = list(range((25600 - 127) // 32, 800))
assert set(expect_ckpt) <= set(alive), (expect_ckpt, alive)
assert set(alive) <= set(expect_ckpt) | set(tail), alive
assert len(f.block_pool.freed) == len(set(f.block_pool.freed)), 'double free'
assert all(b not in alive for b in f.block_pool.freed)
print('PASS: kept checkpoint blocks', [a for a in alive if a not in tail][:9], '... total kept', len(alive), 'freed', len(f.block_pool.freed))
