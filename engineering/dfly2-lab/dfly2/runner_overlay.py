"""Generate a lab-only V2 runner overlay; never edit the source in place."""

import argparse
import os
from pathlib import Path
import sys
from functools import wraps


def step_boundary(method):
    """execute -> sample is the only legal lifetime of a publication."""
    execute = method.__name__ == 'execute_model'

    @wraps(method)
    def run(self, *args, **kwargs):
        spec = self.speculator
        if not hasattr(spec, 'begin_target_step'):
            return method(self, *args, **kwargs)
        if execute:
            spec.end_target_step()  # cancelled step without sample_tokens
        try:
            result = method(self, *args, **kwargs)
        except BaseException:
            spec.end_target_step()
            raise
        if not execute or self.execute_model_state is None:
            spec.end_target_step()
        return result
    return run


def piecewise(runner, inputs, dummy):
    manager = runner.cudagraph_manager
    spec = runner.speculator
    live = not dummy and hasattr(spec, 'begin_target_step')
    if live:
        if not manager.use_breakable_cg:
            raise RuntimeError('DFly2 requires replayed attention breaks')
        manager.breakable_cg_runner.is_debugging_mode = True  # fork checks captured input addresses
        spec.begin_target_step()
    output = manager.run_pw_graph(runner.model, inputs)
    if live and not all(spec.adapter.capture.snapshots.values()):
        raise RuntimeError('PIECEWISE missing current-generation DFly2 index publication')
    return output


def _change(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"DFly2 runner source drift at {old.splitlines()[0]!r}")
    return source.replace(old, new, 1)


def rewrite(source):
    if os.getenv('DFLY2_PROPOSAL_BUDGET') == '1':
        marker = '            self.speculator.init_cudagraph_manager(cudagraph_mode)'
        source = _change(source, marker, marker + '''
            from proposal_budget import make_manager
            self.proposal_manager = make_manager(self.req_states, self.compilation_config.cudagraph_capture_sizes)''')
        marker = '                self.adaptive_verification.add_request(req_index)'
        source = _change(source, marker, marker + '\n            self.proposal_manager.add_request(req_index)')
        marker = '            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens'
        source = _change(source, marker, '''            from proposal_budget import admit
            widths = admit(self.proposal_manager, input_batch,
                           self.speculator.draft_token_confidence_probs, draft_tokens)
''' + marker)
        marker = '                input_batch, draft_tokens[:, :num_spec_tokens]\n            )'
        source = _change(source, marker, marker + '''
            if not input_batch.has_structured_output_reqs:
                # Handler keeps integer placeholder lengths for ordinary requests.
                self.draft_tokens_handler._draft_tokens_by_req.update(
                    zip(input_batch.req_ids, widths, strict=True))''')
    for name in ('execute_model', 'sample_tokens'):
        signature = f'    def {name}(\n'
        source = _change(source, signature, '    @__import__("runner_overlay").step_boundary\n' + signature)
    source = _change(source,
        '                        model_output = self.cudagraph_manager.run_pw_graph(\n'
        '                            self.model, model_inputs\n'
        '                        )',
        '                        from runner_overlay import piecewise\n'
        '                        model_output = piecewise(self, model_inputs, dummy_run)')
    if os.getenv('DFLY2_ITER_PROF') == '1':
        source = _change(source, '            with use_workspace_lane(self._draft_workspace_lane):\n                draft_tokens = self.speculator.propose(',
            '            from iteration_prof import complete_draft\n'
            '            with complete_draft(), use_workspace_lane(self._draft_workspace_lane):\n                draft_tokens = self.speculator.propose(')
    source = _change(source,
        "                self.speculator = init_speculator(\n"
        "                    self.vllm_config, self.device, self.req_states\n"
        "                )",
        "                import os as _dfly2_os\n"
        "                if _dfly2_os.environ.get('DFLY2_LAB') == '1':\n"
        "                    from speculator import DFly2Speculator\n"
        "                    self.speculator = DFly2Speculator(self.vllm_config, self.device)\n"
        "                else:\n"
         "                    self.speculator = init_speculator(\n"
         "                        self.vllm_config, self.device, self.req_states\n"
         "                    )\n"
         "                if _dfly2_os.environ.get('DFLY2_FORCE_PROPOSALS'):\n"
         "                    from forced_width import install as _install_forced_width\n"
         "                    _install_forced_width(self.speculator)")
    if os.environ.get('DFLY2_REPLAY_DIR'):
        source = _change(source,
            "                        # Eager (NONE): call the raw model directly.\n"
            "                        model_output = self.model(**model_inputs)",
            "                        # Eager (NONE): call the raw model directly.\n"
            "                        if not dummy_run and hasattr(self.speculator, 'begin_target_step'):\n"
            "                            self.speculator.begin_target_step()\n"
            "                            try:\n"
            "                                from live_replay import trace_target\n"
            "                                with trace_target(self.model, input_batch):\n"
            "                                    model_output = self.model(**model_inputs)\n"
            "                            except BaseException:\n"
            "                                self.speculator.end_target_step()\n"
            "                                raise\n"
            "                        else:\n"
            "                            if not dummy_run:\n"
            "                                from live_replay import trace_target\n"
            "                                with trace_target(self.model, input_batch):\n"
            "                                    model_output = self.model(**model_inputs)\n"
            "                            else:\n"
            "                                model_output = self.model(**model_inputs)")
    else:
        # No tensor tracing: keep the DFly2 target-step hooks (the speculator
        # needs begin/end around the target forward) but do not wrap the call
        # in trace_target, which would break PIECEWISE graph capture.
        source = _change(source,
            "                        # Eager (NONE): call the raw model directly.\n"
            "                        model_output = self.model(**model_inputs)",
            "                        # Eager (NONE): call the raw model directly.\n"
            "                        if not dummy_run and hasattr(self.speculator, 'begin_target_step'):\n"
            "                            self.speculator.begin_target_step()\n"
            "                            try:\n"
            "                                model_output = self.model(**model_inputs)\n"
            "                            except BaseException:\n"
            "                                self.speculator.end_target_step()\n"
            "                                raise\n"
            "                        else:\n"
            "                            model_output = self.model(**model_inputs)")
    source = _change(source,
        "            spec_hidden_states = get_drafter_hidden_states(\n"
        "                self.model, draft_hidden_states\n"
        "            )",
        "            spec_hidden_states = (\n"
        "                draft_hidden_states if hasattr(self.speculator, 'begin_target_step')\n"
        "                else get_drafter_hidden_states(self.model, draft_hidden_states)\n"
        "            )")
    compile(source, "dfly2-lab-model-runner", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    sys.stdout.write(rewrite(args.source.read_text()))
