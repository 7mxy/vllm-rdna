# Numerical correctness and tested scope

The historical contract is equality against the frozen target reference,
including token IDs and bit patterns of logprobs, not tolerance-based agreement
with every framework or arbitrary changes in GEMM reduction order.

* `evidence/correctness-final-20261214.json`: 4/4 synthetic sanity cases,
  deterministic chat and repeated completion bitwise logprobs.
* `evidence/prefix-final-20261214.json`: final serial first-visit/repeat pairs,
  two prefix sizes and two shared-prefix suffixes, non-thinking templated chat,
  max32 greedy outputs and logprobs20; numerical smoke pass, 12 comparisons,
  token IDs and logprobs bitwise. Per-request output arrays are withheld.
* Historical long-context records and executable probes are retained in
  `history/RUNLOG.md` and `validation/`. Configured maximum length and allocated
  KV capacity alone do not prove arbitrary 450K-workload numerical equivalence.
  Historical needle/retrieval and long-logprob gates have their recorded scopes.
* `VLLM_DSV4_CANONICAL_{PREFILL,DECODE}_INDICES=1` and deterministic top-k
  stabilize sparse-index sets and consumption ordering. Shared-index publication
  and request/generation identity are separately tested in the DFly2 lab.
* Sparse-MLA reduction geometry changes numerical results. With 16 heads/rank,
  automatic splits are `max(1,min(32,288//(rows*(H/4))))`: width 4 -> 18;
  6 -> 12; 8 -> 9; 12 -> 6; 16 -> 4. The experimental exact wider verifier
  forces the historical width-4 18-partition geometry. Its slower width-12
  graph behavior is measured but not root-caused.
* Ordered TP reduction defines a canonical reference differing from RCCL ring
  addition order. Native kernel self-checks and dequant parity are scoped to
  the logged inputs, shapes and checked call counts.

The historical benchmark result contains a missing-reference error. It does
not itself supply a correctness pass. The final gate receipts are independent.
The adaptive 5a arm's one 8K no-prefix-hit logprob divergence is a failed gate,
even though token IDs agree. No universal bitwise-equivalence claim follows.

Executable clients: `validation/v41_correctness.py`, `validation/prefix_probe.py`,
`validation/long_logprob_probe.py` where present, plus historical regression
scripts. They issue inference and belong on an explicitly selected isolated
test instance. This publication ran CPU-only regression suites, not those
GPU-backed probes. See `REPRODUCIBILITY.md` for commands.
