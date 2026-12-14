"""Opt-in eager V2 speculator; never imported by the stock DSpark path."""

import os
from collections import Counter
import json
from time import perf_counter

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, get_forward_context, set_forward_context
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

from draft_core import compact_layer
from fork_model import build_fork_core
from runner_adapter import EagerRunnerAdapter


class DFly2Speculator(DraftModelSpeculator):
    def __init__(self, vllm_config, device):
        super().__init__(vllm_config, device)
        if (not 1 <= self.num_speculative_steps <= 5 or self.use_draft_logits
                or self.enable_adaptive_verification or self.draft_watermarker is not None):
            raise ValueError("DFly2 lab requires greedy depth 1–5 without FULL adaptive graphs or watermarking")
        self.graph_target = not vllm_config.model_config.enforce_eager
        self.proposal_budget = os.getenv('DFLY2_PROPOSAL_BUDGET') == '1'
        if self.proposal_budget and (not self.graph_target or vllm_config.scheduler_config.async_scheduling):
            raise ValueError('DFly2 proposal admission requires synchronous PIECEWISE scheduling')
        if self.graph_target:
            from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
            cfg = vllm_config.compilation_config
            if (cfg.cudagraph_mode != CUDAGraphMode.PIECEWISE or not is_breakable_cudagraph_enabled(cfg)
                    or os.getenv('DFLY2_REPLAY_DIR') or os.getenv('DFLY2_DIAGNOSTIC') == '1'):
                raise ValueError('DFly2 requires breakable PIECEWISE without tensor tracing')
        self.max_context = self.max_model_len
        self.diagnostic = os.environ.get('DFLY2_DIAGNOSTIC') == '1'
        self._diagnostic_done = False

    def load_draft_model(self, target_model, target_attn_layer_names):
        props = torch.cuda.get_device_properties(self.device)
        if getattr(props, 'gcnArchName', '').split(':')[0] != 'gfx1030':
            raise ValueError('DFly2 Phase 2 requires gfx1030')
        allocated_before = torch.cuda.memory_allocated(self.device)
        self.core = build_fork_core(self.vllm_config, target_model, self.device,
                                    os.environ["DFLY2_WEIGHTS"], os.environ["DFLY2_ANGEL_CONFIG"])
        target = (target_model.get_language_model() if hasattr(target_model, "get_language_model")
                  else target_model)
        attention = [target.model.layers[i].attn for i in (28, 32, 36)]
        self.adapter = EagerRunnerAdapter(self.core, attention, self.max_context,
                                          fnuz=current_platform.fp8_dtype() == torch.float8_e4m3fnuz)
        self.adapter.proposal_width = self.num_speculative_steps
        sources = {i: layer.attn for i, layer in enumerate(target.model.layers)
                   if getattr(layer.attn, 'indexer', None) is not None}
        self.adapter.install_capture(lambda: get_forward_context().attn_metadata,
                                     eager_break_during_capture, sources)
        if self.diagnostic:
            if any(type(module).__name__.startswith('DSpark') for module in target_model.modules()):
                raise ValueError('the target still owns a DSpark module in the DFly2 arm')
            inventory = Counter()
            embedding = self.core.model.embed_tokens
            shared_ids = {id(t) for t in (*embedding.parameters(), *embedding.buffers())}
            for tensor in (*self.core.parameters(), *self.core.buffers()):
                if tensor.device != self.device:
                    raise ValueError(f'unexpected draft tensor placement: {tensor.device}')
                if id(tensor) not in shared_ids:
                    inventory[str(tensor.dtype)] += tensor.numel() * tensor.element_size()
            print('DFLY2_LOAD ' + json.dumps(dict(device=str(self.device), arch=props.gcnArchName,
                  target_dspark_modules=0, depth=self.num_speculative_steps,
                  private_bytes_by_dtype=dict(inventory), allocated_before=allocated_before,
                  allocated_after=torch.cuda.memory_allocated(self.device),
                  reserved_after=torch.cuda.memory_reserved(self.device))), flush=True)
        return self.core

    def _validate_local_argmax_reduction(self):
        # The core always uses the shared target's vocabulary-parallel argmax.
        pass

    def set_attn(self, model_state, kv_cache_config, block_tables, target_input_buffers, target_attn_groups):
        if self.draft_attn_layer_names:
            raise ValueError("DFly2 must not reserve its own KV cache groups")

    def init_cudagraph_manager(self, cudagraph_mode):
        expected = CUDAGraphMode.PIECEWISE if self.graph_target else CUDAGraphMode.NONE
        if cudagraph_mode != expected:
            raise ValueError(f'DFly2 target dispatch changed: expected {expected}, got {cudagraph_mode}')

    def capture(self):
        # Only the target manager records. Draft inputs are reconstructed from
        # live batch metadata and target KV after verifier rollback.
        pass

    def update_max_model_len(self, max_model_len):
        self.max_context = max_model_len
        if hasattr(self, "adapter"):
            self.adapter.max_model_len = max_model_len

    def begin_target_step(self):
        self.adapter.capture.begin_step()

    def end_target_step(self):
        self.adapter.capture.end_step()

    def prepare_propose(self, input_batch, num_sampled, num_rejected, sampler):
        # No probabilistic draft state to initialize.
        pass

    def _probe_core(self, bonus, anchors, active, hidden, layers):
        depth = self.num_speculative_steps
        args = (bonus, anchors, active, hidden, layers)
        if not self.diagnostic or self._diagnostic_done:
            return self.core(*args, depth=depth)
        # First use only; isolate the draft from target timing. Deliberate
        # synchronizations are confined to the diagnostic arm.
        # One untimed warmup: lazy kernel/workspace initialization and the
        # fork's one-shot shape self-checks run here, not in the measured and
        # compared steady state.
        self.core(*args, depth=depth)
        torch.cuda.synchronize(self.device)
        strict = os.environ.get('DFLY2_PROBE_STRICT') == '1'
        timings = []
        outputs = []
        for _ in range(4):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(self.device)
            wall = perf_counter()
            start.record()
            tokens = self.core(*args, depth=depth)
            end.record()
            end.synchronize()
            timings.append({'wall_ms': (perf_counter() - wall) * 1000, 'stream_ms': start.elapsed_time(end)})
            if (tokens.shape != (bonus.numel(), depth) or tokens.dtype != torch.long
                    or tokens.device != self.device or ((tokens < 0) | (tokens >= self.vocab_size)).any().item()):
                raise ValueError('invalid standalone DFly2 draft IDs')
            outputs.append(tokens)
        # The draft MoE GEMM (csrc/rocm/mxfp4_dot2_moe.cu:212-234) splits K
        # across blockIdx.z and accumulates partials with fp16 atomics, so the
        # draft argmax is ULP-unstable on degenerate (zero) dummy inputs. That
        # affects proposals only; the target verifier remains authoritative.
        # Report it, and keep a strict bitwise gate behind DFLY2_PROBE_STRICT.
        reference = outputs[0]
        diff = torch.zeros_like(reference, dtype=torch.bool)
        for other in outputs[1:]:
            diff |= reference != other
        distinct = int(diff.sum().item())
        distinct_runs = len({tuple(t.flatten().tolist()) for t in outputs})
        if distinct:
            print('DFLY2_NONDET ' + json.dumps(dict(
                device=str(self.device), distinct_positions=distinct,
                distinct_runs=distinct_runs, token_ids=[t.tolist() for t in outputs])), flush=True)
            if strict:
                raise ValueError('standalone DFly2 draft changed on identical input')
        output = reference
        print('DFLY2_CORE ' + json.dumps(dict(device=str(self.device), positions=anchors.tolist(),
              token_ids=output.tolist(), shape=list(output.shape), samples=timings,
              distinct_positions=distinct, distinct_runs=distinct_runs,
              peak_allocated=torch.cuda.max_memory_allocated(self.device),
              peak_reserved=torch.cuda.max_memory_reserved(self.device))), flush=True)
        self._diagnostic_done = True
        return output

    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                 num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
                 dp_sync_state=None, dummy_run=False, skip_attn_for_dummy_run=False, mm_inputs=None,
                 is_profile=False, num_speculative_tokens=None):
        # The runner exits the target context before proposing. Native MoE
        # custom ops resolve their layer through the draft forward context.
        # Three private layers each process all six trained block slots.
        tokens = input_batch.num_reqs * self.core.block_size
        with set_forward_context(
            None, self.vllm_config, num_tokens=tokens,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            batch_descriptor=BatchDescriptor(num_tokens=tokens),
        ):
            return self._propose(input_batch, attn_metadata, slot_mappings, last_hidden_states,
                                 aux_hidden_states, num_sampled, num_rejected, last_sampled,
                                 next_prefill_tokens, temperature, seeds, dp_sync_state,
                                 dummy_run, skip_attn_for_dummy_run, mm_inputs, is_profile,
                                 num_speculative_tokens)

    def _propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                 num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
                 dp_sync_state=None, dummy_run=False, skip_attn_for_dummy_run=False, mm_inputs=None,
                 is_profile=False, num_speculative_tokens=None):
        if dummy_run:
            # Peak profiling must exercise the draft model and TP collectives
            # before the target KV cache is allocated.
            count = input_batch.num_reqs
            device = last_hidden_states.device
            latent = torch.zeros((count, 512, 512), dtype=torch.bfloat16, device=device)
            valid = torch.ones((count, 512), dtype=torch.bool, device=device)
            active = valid[:, 0]
            layers = [compact_layer(latent, valid, latent[:, :128], valid[:, :128], active)
                      for _ in range(3)]
            anchors = torch.full((count,), 512, dtype=torch.long, device=device)
            hidden = torch.zeros((count, 5120), dtype=torch.bfloat16, device=device)
            return self._probe_core(torch.zeros_like(anchors), anchors, active, hidden, layers)
        if last_hidden_states.ndim != 2 or last_hidden_states.shape[1] != 5120:
            raise ValueError("DFly2 needs the normalized target output, not pre-HC MTP hidden state")
        depth = self.num_speculative_steps if num_speculative_tokens is None else num_speculative_tokens
        confidence = None
        if self.proposal_budget:
            confidence = self.draft_token_confidence_probs[:input_batch.num_reqs].zero_()
        return self.adapter.propose(input_batch, attn_metadata, last_hidden_states,
                                    num_sampled, num_rejected, last_sampled, temperature,
                                    depth=depth, confidence=confidence)
