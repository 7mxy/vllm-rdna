"""Cheapest regression tests for bounded, byte-identical source checkpoints."""
from pathlib import Path
import tempfile
import unittest

from checkpoint import MAX_SNAPSHOT, snapshot


class CheckpointTests(unittest.TestCase):
    def test_snapshot_preserves_original_bytes_and_records_hash(self):
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as tmp:
            root = Path(tmp)
            original = root/'original.py'
            original.write_bytes(b'baseline\n')
            entry = snapshot(original, root/'run/snapshots', 0)
            self.assertEqual(original.read_bytes(), b'baseline\n')
            self.assertEqual((root/'run'/entry['snapshot']).read_bytes(), b'baseline\n')
            self.assertEqual(len(entry['sha256']), 64)

    def test_oversized_snapshot_fails_before_copy(self):
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as tmp:
            root = Path(tmp)
            original = root/'large'
            with original.open('wb') as stream:
                stream.truncate(MAX_SNAPSHOT+1)
            with self.assertRaisesRegex(RuntimeError, 'size guard'):
                snapshot(original, root/'snapshots', 0)
            self.assertFalse((root/'snapshots').exists())


if __name__ == '__main__':
    unittest.main()
