import os, sys, types, json, tempfile, time
d = tempfile.mkdtemp(); os.environ.update(ARM_OUT=d, DSV4_KP_P2P_PROBE='1', DSV4_KP_P2P_STALL_S='2', DSV4_KP_P2P_LINGER_S='3')
import torch, kp_p2p_probe as p
torch.cuda.synchronize = lambda device=None: time.sleep(float(os.environ.get('FAKE_SYNC', '0')))
torch.cuda.is_current_stream_capturing = lambda: False
p._fresh_stream_test = lambda device, result: result.update(fresh0='fake')
m = types.ModuleType('fake')
class C:
    disabled = False
    def all_reduce(self, t, out=None): return t + 1
m.PyNcclCommunicator = C
p.install_module(m)
c = C(); x = torch.zeros(4)
assert float(c.all_reduce(x).sum()) == 4.0
time.sleep(1.5)
rows = [json.loads(l) for l in open(p._out('kp-p2p-calls-pid%d.jsonl'))]
assert rows[0]['event'] == 'installed' and 'collective_ms' in rows[1], rows
assert os.path.exists(p._out('kp-p2p-sample-pid%d.jsonl'))
print('ok basic', d)
if len(sys.argv) > 1:
    os.environ['FAKE_SYNC'] = '30'
    c.all_reduce(x)
