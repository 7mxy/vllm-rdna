"""Existing target-reference matrix, synchronized c4 client submission only."""
import concurrent.futures
from pathlib import Path
import sys
import threading
from unittest.mock import patch

sys.path.insert(0, '/opt/deepseek-v41/host/projects/dsv4-fast-correct-dspark-20261104')
import target_reference_client as original

_Pool = concurrent.futures.ThreadPoolExecutor


class SynchronizedPool(_Pool):
    def map(self, function, *iterables, timeout=None, chunksize=1):
        barrier = threading.Barrier(self._max_workers)
        def submit_together(*args):
            barrier.wait(timeout=20)
            return function(*args)
        return super().map(submit_together, *iterables, timeout=timeout, chunksize=chunksize)


if __name__ == '__main__':
    with patch.object(concurrent.futures, 'ThreadPoolExecutor', SynchronizedPool):
        original.main()
