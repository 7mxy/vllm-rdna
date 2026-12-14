"""Default-off eager-only original native per-query decode partition policy."""
import functools
import os

import torch


def single_query_call(original,kwargs):
    """Use original CSR offsets and packed caches, without host pointer reads."""
    for query in range(kwargs['q'].shape[0]):
        arguments=dict(kwargs)
        for name in ('q','output'):
            arguments[name]=kwargs[name][query:query+1]
        for name in ('swa_ragged_indptr','topk_ragged_indptr'):
            value=kwargs.get(name)
            arguments[name]=None if value is None else value[query:query+2]
        original(**arguments)


def install(module):
    if os.environ.get('DSV4_SINGLE_QUERY_NATIVE_DECODE')!='1':
        return
    if os.environ.get('EAGER')!='1':
        raise RuntimeError('Single-query native partition is not graph-qualified; EAGER=1 required')
    original=module._hip_sparse_attn_decode
    @functools.wraps(original)
    def decode(**kwargs):
        if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Single-query native partition must execute eagerly')
        return single_query_call(original,kwargs)
    module._hip_sparse_attn_decode=decode
