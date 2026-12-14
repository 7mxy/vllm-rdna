"""Established strict 58,996-token retrieval evaluator plus actual SSE TTFT.

Only timing fields are added to the existing evaluator's function. Recovery,
exact-match, operational classification and the original 64-token gate remain.
"""
import ast
import inspect
import json
import os
from pathlib import Path
import sys

WORKSPACE = Path('/opt/deepseek-v41/historical-projects/dsv4-firstdiv-control-fix/dsv4-qual-20261103')
sys.path.insert(0, str(WORKSPACE))
os.environ.update(QUAL_MODE='single', QUAL_REPEATS='2', QUAL_TIMEOUT='600',
                  QUAL_KEYS='MERIDIAN-48271,ORCHARD-71539', QUAL_SKIP_PROVENANCE='1',
                  QUAL_BASE=os.environ.get('FAST_BASE', 'http://127.0.0.1:18321'),
                  QUAL_LABEL=os.environ['FAST_ARM'])
import qual_client

source = inspect.getsource(qual_client.one)
source = source.replace('row.update(actual=text,',
    "row.update(ttft_seconds=(stream.first_token - started if stream.first_token is not None else None), "
    "first_token_perf_counter=stream.first_token, request_start_perf_counter=started, "
    "prefill_tokens_per_second=(item['tokens'] / (stream.first_token - started) if stream.first_token is not None else None), actual=text,")
exec(compile(ast.parse(source), str(WORKSPACE / 'qual_client.py'), 'exec'), qual_client.__dict__)

if __name__ == '__main__':
    qual_client.main()
