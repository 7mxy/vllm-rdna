"""CPU-only capacity-proof, metadata lifetime and bounded correction regressions."""
import gc,hashlib,json,sys,tempfile,types,unittest,weakref
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE/'runtime-site'))
from j46_diagnostics.memory_admission import Capacity,decision,UnsafeMemory,TelemetryUnavailable,BUDGET,PAIRS
from j46_diagnostics.observer import Observer
import forward_recovery as f


def view(**updates):
    row=dict(pci='0000:03:00.0',device=0,sysfs_vram_free_bytes=100*1024**2,
             torch_runtime_free_bytes=0,reserved_bytes=2*1024**3,allocated_bytes=1024**3)
    row.update(updates);return row


def fake_torch(oom=False):
    state=types.SimpleNamespace(events=0,records=0,syncs=0,allocs=0,lease=None)
    class OOM(RuntimeError):pass
    class Buffer:
        def __getitem__(self,key):return self
        def zero_(self):return self
        def numel(self):return BUDGET
    class Event:
        def __init__(self,**kwargs):state.events+=1
        def record(self,*args):state.records+=1
    def empty(size,**kwargs):
        state.allocs+=1
        if oom:raise OOM('actual allocation failed')
        assert size==BUDGET
        value=Buffer();state.lease=weakref.ref(value);return value
    def sync():state.syncs+=1
    return types.SimpleNamespace(empty=empty,uint8='uint8',OutOfMemoryError=OOM,
        cuda=types.SimpleNamespace(Event=Event,current_device=lambda:0,synchronize=sync)),state


class Tests(unittest.TestCase):
    def test_zero_global_free_not_zero_allocatable_when_proven(self):
        result=decision(view(),view(),True,True)
        self.assertTrue(result['admitted']);self.assertFalse(result['old_guard_would_admit'])
        self.assertEqual(result['minimum_capacity_bytes'],32*1024**2)
    def test_physical_margin_cannot_be_bypassed_by_cached_bytes(self):
        with self.assertRaises(UnsafeMemory):decision(view(),view(sysfs_vram_free_bytes=BUDGET-1),True,True)
    def test_device_mapping_must_be_consistent(self):
        with self.assertRaises(TelemetryUnavailable):decision(view(),view(device=1),True,True)
    def test_allocation_and_event_proof_both_required(self):
        for allocation,pool in ((False,True),(True,False)):
            with self.assertRaises(UnsafeMemory):decision(view(),view(),allocation,pool)
    def test_actual_event_pool_reused_no_lease_leak(self):
        torch,state=fake_torch();capacity=Capacity(torch,view)
        record=capacity.prepare();gc.collect()
        self.assertEqual(record['status'],'ADMITTED');self.assertIsNone(state.lease())
        self.assertEqual(state.events,2*(PAIRS+1))
        pair=capacity.pair(0);capacity.prepare()
        self.assertIs(capacity.pair(0)[0],pair[0]);self.assertEqual(state.events,2*(PAIRS+1))
        self.assertEqual(state.allocs,2)
    def test_real_allocation_failure_is_unsafe_not_retry(self):
        torch,state=fake_torch(oom=True);capacity=Capacity(torch,view)
        with self.assertRaises(UnsafeMemory):capacity.prepare()
        self.assertTrue(capacity.last['unsafe']);self.assertFalse(capacity.ready)
    def test_retention_budget_counts_unique_payload_and_never_exceeds_lease(self):
        torch,_=fake_torch();capacity=Capacity(torch,view);capacity.prepare()
        def tensor(address,n):return types.SimpleNamespace(data_ptr=lambda:address,numel=lambda:n,element_size=lambda:1)
        first=tensor(1,8*1024**2)
        self.assertTrue(capacity.claim([first,first]));self.assertEqual(capacity.retained,8*1024**2)
        self.assertFalse(capacity.claim([tensor(2,30*1024**2)]));self.assertEqual(capacity.retained,8*1024**2)
    def test_gather_snapshot_retains_geometry_not_huge_workspace(self):
        class Tensor:
            def __init__(self,shape,address,size=4):self.shape,self.address,self.size=shape,address,size
            def data_ptr(self):return self.address
            def stride(self,index):return 16
            def element_size(self):return self.size
            def numel(self):return 1
            def detach(self):return self
            def clone(self):return Tensor(self.shape,self.address+100,self.size)
        with tempfile.TemporaryDirectory() as temp:
            obs=Observer(None,temp)
            obs.timed=lambda name,fn,args,kwargs:fn(*args,**kwargs)
            out,cache=Tensor((1,1000000,512),1,2),Tensor((1000,2336),2,1)
            ow,cw=weakref.ref(out),weakref.ref(cache)
            from j46_diagnostics.observer import LOCAL
            LOCAL.layer=2
            args=(out,cache,Tensor((1,),3),None,Tensor((1,4),4),4,0)
            obs.snapshot_gather(args,{})
            del args,out,cache;gc.collect()
            self.assertIsNone(ow());self.assertIsNone(cw())
            saved=obs.gathers[0][1]
            self.assertNotIn('out',saved);self.assertNotIn('k_cache',saved)
            self.assertEqual(saved['out_geometry']['shape'],(1,1000000,512))
    def marker(self,directory,category='diagnostic_metadata',error='field mapping incorrect'):
        root=directory/'evidence';root.mkdir(exist_ok=True)
        (root/'diagnostic-failure-test.json').write_text(json.dumps(dict(failure_class=category,error=error,diagnostic_only=True,unsafe=False)))
    def test_known_diagnostic_failure_recoverable_only_as_explicit_diagnostic(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp);self.marker(path)
            self.assertTrue(f.classify(f.DiagnosticFailure('observations rejected'),path)['recoverable'])
            self.assertFalse(f.classify(RuntimeError('worker crashed'),path)['recoverable'])
    def test_numeric_mismatch_always_unsafe_even_with_diagnostic_marker(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp);self.marker(path)
            result=f.classify(RuntimeError('Strict diagnostic output comparison failed'),path)
            self.assertFalse(result['recoverable']);self.assertEqual(result['failure_class'],'numerical_mismatch')
    def test_bad_membership_is_not_relabelled_routine(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp);self.marker(path,error='Referenced workspace row was not materialized')
            self.assertFalse(f.classify(f.DiagnosticFailure('bad CSR'),path)['recoverable'])
    def test_actual_unsafe_admission_prevents_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp);self.marker(path)
            (path/'evidence/x-admission-step40-pid1.json').write_text('{"unsafe":true}')
            self.assertFalse(f.classify(f.DiagnosticFailure('bad'),path)['recoverable'])
    def test_third_retry_same_class_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp);(path/'correction-ledger.json').write_text('{"diagnostic_metadata":2}')
            with self.assertRaisesRegex(RuntimeError,'budget exhausted'):
                f.wait_for_correction(dict(failure_class='diagnostic_metadata'),dict(name='cell'),path,path,
                    dict(max_corrective_retries_per_class=2),lambda *args:None,100)
    def test_blind_retry_or_bad_cpu_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            path=Path(temp);report=path/'tests.json'
            report.write_text('{"passed":true,"torch_imported":false,"source_sha256":{}}')
            pending=dict(failure_id='known')
            with self.assertRaises(ValueError):f.validate_response(dict(failure_id='other',action='retry'),pending,ROOT)
            with self.assertRaisesRegex(ValueError,'demonstrated correction'):
                f.validate_response(dict(failure_id='known',action='retry',cpu_test_report=str(report)),pending,ROOT)
    def test_numerical_or_supervisor_mutation_not_allowed(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            path=Path(temp);report=path/'tests.json'
            report.write_text('{"passed":true,"torch_imported":false,"source_sha256":{}}')
            response=dict(failure_id='known',action='retry',cpu_test_report=str(report),diagnostic_file_updates={str(HERE/'window.py'):'bad'})
            with self.assertRaisesRegex(ValueError,'numerical/runtime/supervisor'):
                f.validate_response(response,dict(failure_id='known'),ROOT)
    def test_timeout_and_recovery_remain_hard_bounded(self):
        profile=(ROOT/'j46-profile.service').read_text();recover=(ROOT/'j46-recover.service').read_text()
        self.assertIn('RuntimeMaxSec=3300',profile);self.assertIn('TimeoutStopSec=90',profile)
        self.assertIn('TimeoutStartSec=1800',recover)
        self.assertLessEqual(3300+90+1800,90*60)

class GateRegression(unittest.TestCase):
    def test_attribution_records_exclude_admission_and_csr(self):
        import tempfile,fresh_process
        with tempfile.TemporaryDirectory() as temp:
            ev=Path(temp)
            for step in (40,41):
                for pid in range(4):
                    (ev/f'prefill32k-step{step}-pid{pid}.json').write_text('{"attention_share":0.5}')
                    (ev/f'prefill32k-admission-step{step}-pid{pid}.json').write_text('{"status":"ADMITTED"}')
                    (ev/f'prefill32k-step{step}-L2-pid{pid}-csr.json').write_text('{}')
            rows=fresh_process.attribution_records(ev)
            self.assertEqual(len(rows),8)
            self.assertTrue(all('attention_share' in r for r in rows))

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    files=[HERE/name for name in ('forward_recovery.py','fresh_process.py','window.py','test_forward.py',
        'runtime-site/j46_diagnostics/memory_admission.py','runtime-site/j46_diagnostics/observer.py')]
    (ROOT/'forward-validation.json').write_text(json.dumps(dict(passed=result.wasSuccessful(),tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),torch_imported='torch' in sys.modules,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
