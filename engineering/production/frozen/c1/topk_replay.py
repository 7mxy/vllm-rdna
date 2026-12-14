"""Lab-only replay of the existing V4.1 sparse top-k metadata launches."""

from dataclasses import dataclass
import os


@dataclass
class RecordedPack:
    # Retain input storage so a recycled pointer cannot hit a stale graph.
    inputs: tuple
    outputs: tuple
    graph: object
    reported: bool = False


def layout(tensor):
    return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device


def record_pack(torch, pack, inputs, block_size, capture_stream):
    topk, requests, table, valid = inputs
    graph = torch.cuda.CUDAGraph()
    # Graph construction only records work. Replay runs on the caller's
    # stream after the indexer and dynamic metadata writes already queued there.
    with torch.cuda.stream(capture_stream):
        graph.capture_begin(capture_error_mode="thread_local")
        try:
            outputs = pack(topk, requests, table, block_size, valid)
        finally:
            graph.capture_end()
    return RecordedPack(inputs, outputs, graph)


def install(module):
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.config import CUDAGraphMode

    torch = module.torch
    cls = module.DeepseekV41ROCMAiterMLAAttention
    eager_decode = cls._decode_topk_ragged
    pack = module.compute_global_topk_ragged_indices_and_indptr

    capture_stream = None

    def decode_topk(self, swa_metadata, attn_metadata, num_decodes, num_decode_tokens):
        nonlocal capture_stream
        context = module.get_forward_context()
        capture = BreakableCUDAGraphCapture.current()
        if (
            context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
            or (capture is not None and capture.capturing_segment)
            or swa_metadata.num_prefills
            or num_decodes not in (1, 2)
            or num_decode_tokens not in (4, 8)
        ):
            return eager_decode(self, swa_metadata, attn_metadata, num_decodes, num_decode_tokens)

        source = self._static_forward_context[self._index_source_prefix]
        if source is self:
            source._topk_ragged_cache = {}
        ratio = self.compress_ratio
        cached = source._topk_ragged_cache.get(ratio)
        if cached is not None:
            return cached

        inputs = (
            self.topk_indices_buffer[:num_decode_tokens],
            swa_metadata.token_to_req_indices,
            attn_metadata.block_table[:num_decodes],
            swa_metadata.is_valid_token[:num_decode_tokens],
        )
        block_size = attn_metadata.block_size // ratio
        key = (ratio, block_size, tuple(layout(tensor) for tensor in inputs))
        entries = getattr(source, "_c1_recorded_packs", None)
        if entries is None:
            entries = source._c1_recorded_packs = {}
        entry = entries.get(key)
        recording_break = capture is not None and not capture.replaying
        if entry is None and len(entries) < 4:
            if capture_stream is None:
                capture_stream = torch.cuda.Stream(device=inputs[0].device)
            entry = entries[key] = record_pack(torch, pack, inputs, block_size, capture_stream)
        if entry is None:
            topk, requests, table, valid = inputs
            result = pack(topk, requests, table, block_size, valid)
        else:
            entry.graph.replay()
            result = entry.outputs
            if not recording_break and not entry.reported:
                print(
                    f"C1 topk replay pid={os.getpid()} source={self._index_source_prefix} "
                    f"ratio={ratio} requests={num_decodes} rows={num_decode_tokens}",
                    flush=True,
                )
                entry.reported = True

        source._topk_ragged_cache[ratio] = result
        return result

    cls._decode_topk_ragged = decode_topk
