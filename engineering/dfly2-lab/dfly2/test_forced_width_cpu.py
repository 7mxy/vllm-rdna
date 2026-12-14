import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import torch

from forced_width import load_plan, wrap_propose


class ForcedWidthTest(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((Path(__file__).parent/'launch/width_plan.json').read_text())
        self.batch = NS(num_reqs=1,num_tokens=14,req_ids=['fixture'],
            positions=torch.arange(14),query_start_loc=torch.tensor([0,14]),
            idx_mapping=torch.tensor([2]),input_ids=torch.tensor(self.plan['prompt']))
        self.rejected = torch.zeros(1,dtype=torch.int32)
        self.bonus = torch.tensor([[0],[0],[1],[0]])
        self.temp = torch.zeros(4)

    def original(self,input_batch,num_rejected,last_sampled,temperature,
                 dummy_run=False,is_profile=False,num_speculative_tokens=None):
        return torch.full((1,3),17,dtype=torch.long)

    def test_armed_overlap_inputs_and_rejection_transition(self):
        with tempfile.TemporaryDirectory() as root:
            wrapped = wrap_propose(self.original,self.plan,root)
            args = self.batch,self.rejected,self.bonus,self.temp
            self.assertEqual(wrapped(*args).tolist(),[[17,17,17]])
            (Path(root)/'armed').touch()
            self.assertEqual(wrapped(*args).tolist(),[[7624,768,81624]])
            self.batch.num_tokens = 4
            self.batch.positions = torch.arange(14,18)
            self.batch.query_start_loc = torch.tensor([0,4])
            self.batch.input_ids = torch.tensor([1,7624,768,81624])
            self.rejected[0] = 3
            self.bonus[2] = 795
            self.assertEqual(wrapped(*args).tolist(),[[41689,8315,5015]])
            self.batch.input_ids[1] = 0
            with self.assertRaisesRegex(RuntimeError,'preceding verification'):
                wrapped(*args)

    def test_non_greedy_bad_bonus_and_warmup_fail_closed(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root)/'armed').touch()
            wrapped = wrap_propose(self.original,self.plan,root)
            args = self.batch,self.rejected,self.bonus,self.temp
            self.temp[2]=1
            with self.assertRaisesRegex(RuntimeError,'greedy'):
                wrapped(*args)
            self.assertEqual(wrapped(*args,dummy_run=True).tolist(),[[17,17,17]])
            self.temp[2]=0
            self.bonus[2]=3
            with self.assertRaisesRegex(RuntimeError,'bonus/width'):
                wrapped(*args)

    def test_plan_drift_is_refused(self):
        path = Path(__file__).parent/'launch/width_plan.json'
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(load_plan(path,expected)['schema'],1)
        with self.assertRaisesRegex(RuntimeError,'source drift'):
            load_plan(path,'0'*64)


if __name__ == '__main__':
    unittest.main()
