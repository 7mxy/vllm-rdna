"""CPU reference for the fork's adaptive draft-budget policy (P4).

The fork already ships a production adaptive-verification path:
`vllm/v1/worker/gpu/spec_decode/adaptive_verification.py`
(`AdaptiveVerificationManager`, enabled by `SpeculativeConfig.enable_adaptive_verification`).
This module is a dependency-free CPU transcription of its decision semantics so
the policy can be tested and projected offline, without vLLM or a GPU:

* survival probability per draft slot = running product of per-slot confidences
  (manager: `survival_probability = np.cumprod(stale_confidences, axis=1)`),
* global ranking of slots by survival, descending, truncated to the total
  draft budget (manager: `np.sort(survival[valid])[::-1]`),
* budget choice maximizing estimated accepted tokens per millisecond
  (manager: `argmax(num_tokens_to_estimated_accepted_tokens / costs)` with
  `costs = draft_cost_ms[num_reqs] + verify_cost_ms[non_draft_total + budget]`),
* slot admission where winners are always a per-request prefix
  (kernel docstring: `_assign_draft_token_budget_kernel`).

Integration status (measured from source, 2026-12-14):

* The lab `DFly2Speculator.__init__` (speculator.py:23-26) raises when
  `enable_adaptive_verification` is set: the DFly2 lab path is greedy argmax
  and produces no per-slot confidence probabilities. Enabling the manager for
  DFly2 therefore requires a confidence source first (e.g. top1-top2 margin at
  each draft slot from the head logits), not just a config flag.
* `DFly2Speculator.init_cudagraph_manager` (speculator.py:74-76) rejects any
  graph mode, so adaptive verification's graph-padded cost tables do not apply
  to DFly2 arms until draft/target capture lands (P6).
* The DSpark path already supports the manager end-to-end; this module is the
  CPU oracle for projecting what depth budgets it would choose on captured
  traces and synthetic confidence.

All functions are pure numpy/torch-CPU. No vLLM import, no GPU probe.
"""

from __future__ import annotations

import numpy as np

MAX_DEPTH = 5


def survival_probabilities(confidences: np.ndarray) -> np.ndarray:
    """Running product of per-slot confidences, shape [num_reqs, num_steps].

    Mirrors the manager's `np.cumprod(stale_confidences.astype(np.float64), axis=1)`.
    Survival only decreases along a request, which is what makes admitted slots
    a per-request prefix.
    """
    conf = np.asarray(confidences, dtype=np.float64)
    if conf.ndim != 2:
        raise ValueError("confidences must be [num_reqs, num_steps]")
    if ((conf < 0.0) | (conf > 1.0)).any():
        raise ValueError("confidences must be probabilities in [0, 1]")
    return np.cumprod(conf, axis=1)


def select_draft_budget(
    confidences: np.ndarray,
    scheduled_drafts: np.ndarray,
    non_draft_tokens_total: int,
    draft_cost_ms: np.ndarray,
    verify_cost_ms: np.ndarray,
    num_bonus_tokens: int = 1,
    max_total_logits: int | None = None,
) -> dict:
    """Choose the global draft budget maximizing accepted tokens per ms.

    CPU transcription of `AdaptiveVerificationManager.get_num_tokens` scoring:

    * `scheduled_drafts[r]` bounds request r's eligible slots (its capacity),
    * scores are the survival probabilities of all eligible slots, sorted
      descending and truncated to `max_draft_budget`,
    * estimated accepted tokens grow as `num_sampling_requests + cumsum(scores)`
      (the manager adds one sampling request when its non-draft tokens reach
      prefill; offline we take the decode case, 0),
    * `costs[b] = draft_cost_ms[num_reqs] + verify_cost_ms[non_draft_total + b]`,
    * the chosen budget is `argmax(accepted / costs)` (ties -> lowest budget).

    Returns a dict with `budget`, `per_request` (prefix counts per request),
    `scores`, and `costs` for inspection.
    """
    conf = np.asarray(confidences, dtype=np.float64)
    caps = np.asarray(scheduled_drafts, dtype=np.int64)
    if conf.ndim != 2 or conf.shape[0] != caps.shape[0]:
        raise ValueError("confidences [num_reqs, num_steps] must match scheduled_drafts [num_reqs]")
    num_reqs, num_steps = conf.shape
    if (caps < 0).any() or (caps > num_steps).any():
        raise ValueError("scheduled_drafts must be in [0, num_steps]")
    survival = survival_probabilities(conf)
    steps = np.arange(num_steps)
    valid = steps[None, :] < caps[:, None]
    scores = np.sort(survival[valid])[::-1]
    if max_total_logits is None:
        max_total_logits = int(caps.sum()) + num_reqs * num_bonus_tokens
    max_draft_budget = min(int(caps.sum()), max(0, max_total_logits - num_reqs * num_bonus_tokens))
    scores = scores[:max_draft_budget]

    draft_cost_ms = np.asarray(draft_cost_ms, dtype=np.float64)
    verify_cost_ms = np.asarray(verify_cost_ms, dtype=np.float64)
    if draft_cost_ms.shape[0] <= num_reqs:
        raise ValueError("draft_cost_ms must cover num_reqs")
    accepted = np.concatenate(([0.0], np.cumsum(scores)))  # decode case: 0 sampling requests
    budget_choices = np.arange(len(accepted))
    costs = draft_cost_ms[num_reqs] + verify_cost_ms[non_draft_tokens_total: non_draft_tokens_total + len(accepted)]
    if costs.shape[0] != accepted.shape[0]:
        raise ValueError("verify_cost_ms too short for the candidate budgets")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(costs > 0, accepted / costs, -np.inf)
    budget = int(np.argmax(ratio))

    # Per-request admission: greedily take globally best slots; survival is
    # monotone per request so winners form a prefix of each request's steps.
    per_request = admit_slots(conf, caps, budget)
    return {
        "budget": budget,
        "per_request": per_request,
        "scores": scores,
        "costs": costs,
        "ratio": ratio,
        "num_tokens": int(non_draft_tokens_total + budget),
    }


def admit_slots(confidences: np.ndarray, capacities: np.ndarray, budget: int) -> list[int]:
    """Per-request admitted draft counts for a global budget (kernel semantics).

    Mirrors `_assign_draft_token_budget_kernel`: admit the globally best
    `budget` (request, step) slots by survival probability. Because survival is
    non-increasing along each request's steps, the admitted set is always a
    prefix; this returns the prefix length per request. Ties break toward the
    lower slot index and then the lower request index (stable sort).
    """
    conf = np.asarray(confidences, dtype=np.float64)
    caps = np.asarray(capacities, dtype=np.int64)
    num_reqs, num_steps = conf.shape
    if budget <= 0:
        return [0] * num_reqs
    if budget >= int(caps.sum()):
        return [int(c) for c in caps]
    survival = survival_probabilities(conf)
    slots = [(survival[r, s], r, s) for r in range(num_reqs) for s in range(int(caps[r]))]
    # Higher survival first; ties break toward the lower request index and then
    # the lower slot index (stable, deterministic).
    slots.sort(key=lambda t: (-t[0], t[1], t[2]))
    admitted = [0] * num_reqs
    remaining = budget
    for _surv, r, s in slots:
        if remaining == 0:
            break
        # Prefix property: a slot is only admissible if all earlier slots of the
        # same request are already admitted.
        if s == admitted[r]:
            admitted[r] += 1
            remaining -= 1
    return admitted


def build_cost_tables(
    draft_curve: list[tuple[int, float]],
    verify_curve: list[tuple[int, float]],
    max_num_reqs: int,
    max_batch_tokens: int,
    cudagraph_limit: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """CPU transcription of `build_cost_tables_from_curves`.

    Step function at or below `cudagraph_limit` (execution pads to the next
    captured size), linear interpolation between profiled points above it, and
    linear extrapolation past the last profiled point. Costs are clamped:
    draft >= 0, verify >= 1e-6.
    """

    def build_table(limit: int, curve: list[tuple[int, float]]) -> np.ndarray:
        xs, ys = np.asarray(curve, dtype=np.float64).T
        ys = np.maximum.accumulate(ys)
        values = np.arange(limit + 1)
        idx = np.searchsorted(xs, values, side="left")
        result = ys[np.minimum(idx, len(xs) - 1)]
        if cudagraph_limit:
            smooth = values > cudagraph_limit
            above = xs > cudagraph_limit
            if smooth.any() and above.any():
                result[smooth] = np.interp(values[smooth], xs[above], ys[above])
        if len(xs) > 1:
            after = values > xs[-1]
            slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            result[after] = ys[-1] + slope * (values[after] - xs[-1])
        return result

    draft_table = np.maximum(build_table(max_num_reqs, draft_curve), 0.0)
    verify_table = np.maximum(build_table(max_batch_tokens, verify_curve), 1e-6)
    return draft_table, verify_table


def leading_run(proposals: np.ndarray, target_tokens: np.ndarray) -> int:
    """Accepted draft slots before the first mismatch (greedy teacher-forced).

    `proposals` are the draft slot tokens [num_steps]; `target_tokens[j]` is the
    served token at proposal position j. Accepted length = 1 + leading run, but
    this function returns the run only; callers add the bonus token.
    """
    run = 0
    for p, t in zip(np.asarray(proposals).ravel(), np.asarray(target_tokens).ravel()):
        if int(p) != int(t):
            break
        run += 1
    return run


def project_depth_policy(
    traces: list[dict],
    draft_cost_ms: float,
    verify_curve: list[tuple[int, float]],
    confidences: np.ndarray | None = None,
    max_num_reqs: int = 4,
) -> dict:
    """Offline projection over captured traces.

    `traces` entries: {"proposals": [depth] ints, "target": [depth] ints}.
    With `confidences=None` the policy is evaluated at fixed depths 1..5 using
    each trace's empirical leading run; with confidences, the budget selector
    runs per trace (one request) and the projection reports the chosen depth
    distribution and expected accepted tokens vs fixed depth.

    Returns {"fixed": {depth: mean_accepted}, "adaptive": {...}} where
    mean_accepted includes the bonus token.
    """
    runs = [leading_run(t["proposals"], t["target"]) for t in traces]
    depths = sorted({len(t["proposals"]) for t in traces})
    fixed: dict[int, float] = {}
    for d in range(1, max(depths) + 1):
        accepted = [1 + min(r, d) for r in runs]
        fixed[d] = float(np.mean(accepted))
    out: dict = {"fixed": fixed, "num_traces": len(traces), "depths_seen": depths}
    if confidences is not None:
        verify_table = build_cost_tables(
            [(1, draft_cost_ms)], verify_curve, max_num_reqs=max_num_reqs,
            max_batch_tokens=max(verify_curve and max(x for x, _ in verify_curve) or 1, 64),
        )[1]
        chosen: list[int] = []
        accepted_total = 0.0
        cost_total = 0.0
        for i, t in enumerate(traces):
            cap = min(len(t["proposals"]), MAX_DEPTH)
            sel = select_draft_budget(
                confidences=np.asarray(confidences[i : i + 1], dtype=np.float64),
                scheduled_drafts=np.array([cap]),
                non_draft_tokens_total=1,  # bonus token
                draft_cost_ms=np.array([0.0, draft_cost_ms]),
                verify_cost_ms=verify_table,
            )
            chosen.append(sel["budget"])
            accepted_total += 1 + min(runs[i], sel["budget"])
            cost_total += draft_cost_ms + verify_table[1 + sel["budget"]]
        out["adaptive"] = {
            "chosen_depths": chosen,
            "mean_chosen_depth": float(np.mean(chosen)) if chosen else 0.0,
            "mean_accepted_per_step": accepted_total / max(len(traces), 1),
            "mean_cost_ms_per_step": cost_total / max(len(traces), 1),
        }
    return out