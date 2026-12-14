"""Existing strict prefill receipts; do not capture natural post-prompt decode."""
import contextlib
import json
import os
from pathlib import Path

from _b43_adapter import original

_impl = original('boundary43')
CURRENT = _impl.CURRENT


def __getattr__(name):
    return getattr(_impl, name)


@contextlib.contextmanager
def capture_forward(runner, input_ids, positions):
    manifest = json.loads(Path(os.environ['B43_MANIFEST']).read_text())
    ids = list(runner.input_batch.req_ids)
    count = len(manifest['requests'][0]['token_ids'])
    n = int(runner.query_start_loc.cpu[len(ids)])
    real_positions = positions[:n].detach().cpu().tolist()
    if real_positions and min(real_positions) >= count:
        if ids != [manifest['requests'][0]['id']] or max(real_positions) >= count + 64:
            raise ValueError('Unplanned decode request or output budget')
        # The exact model execution is unchanged; only prefill has fixed token receipts.
        yield
        return
    with _impl.capture_forward(runner, input_ids, positions):
        yield
