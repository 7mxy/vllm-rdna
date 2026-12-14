from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from native_profile import install_ranges, parameter_inventory


class NativeProfileTest(unittest.TestCase):
    def test_ranges_do_not_modify_outputs_and_close_on_exception(self):
        class Failing(nn.Module):
            def forward(self, value):
                raise RuntimeError('fixture')
        model = nn.Module()
        model.mtp_fusion = nn.Identity()
        events = []
        class Scope:
            def __init__(self, label):
                self.label = label
            def __enter__(self):
                events.append(('enter',self.label))
            def __exit__(self,*args):
                events.append(('exit',self.label))
        with patch('torch.profiler.record_function', Scope):
            handles = install_ranges(model)
            value = torch.ones(1,2)
            self.assertIs(model.mtp_fusion(value), value)
            for handle in handles:
                handle.remove()
            model.mtp_fusion = Failing()
            handles = install_ranges(model)
            with self.assertRaisesRegex(RuntimeError,'fixture'):
                model.mtp_fusion(value)
            for handle in handles:
                handle.remove()
        self.assertEqual([x[0] for x in events], ['enter','exit','enter','exit'])

    def test_inventory_deduplicates_aliases_and_excludes_shared_embedding(self):
        model = nn.Module()
        model.embed_tokens = nn.Embedding(4,2)
        model.weight = nn.Parameter(torch.ones(2,2))
        model.register_buffer('view',model.weight.detach().view(4))
        with tempfile.TemporaryDirectory(dir='/tmp/kilo') as root:
            result = parameter_inventory(model,Path(root)/'inventory.json')
        self.assertEqual(result['unique_registered_bytes'],16)


if __name__ == '__main__':
    unittest.main()
