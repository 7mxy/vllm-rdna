"""O1 ownership/protocol tests with fake storage/streams, never torch or a GPU."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import ast
import importlib
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import dsv4_splitk_o1 as o1


class Storage:
    def __init__(self, shape):
        self.shape, self.data = shape, {}
    def narrow(self, dim, start, count):
        assert dim==0 and start==0 and count<=self.shape[0]
        return View(self,(count,))


class View:
    def __init__(self, root, shape):
        self.root, self.shape = root, shape
    def view(self, shape):
        return View(self.root, shape)


class Backend:
    def __init__(self):
        self.allocations=[]
        self.owner=object()
    def allocate(self, shape):
        root=Storage(shape)
        self.allocations.append(root)
        return root
    def view(self, root, shape):
        return View(root,shape)


def root(view):
    return view.root if isinstance(view,View) else view


class PoolTests(unittest.TestCase):
    def test_shape_tail_and_floor_are_exact(self):
        self.assertEqual(o1.workspace_shape(384,5,2,8),(2,4,8))
        self.assertEqual(o1.workspace_shape(4096,4192,8,4096),(16,4192,4096))

    def test_invalid_geometry_refused(self):
        for args in [(256,1,1,8),(257,1,1,8),(384,0,1,8),(384,1,8,8),(384,1,3,8),(384,1,1,7),(384.,1,1,8)]:
            with self.subTest(args=args),self.assertRaises(ValueError):
                o1.workspace_shape(*args)

    def test_geometry_memoization_is_bounded(self):
        for n in range(1,100):
            o1.workspace_shape(384,n,1,8)
        self.assertLessEqual(o1.workspace_shape.cache_info().currsize,32)

    def test_same_stream_reuses_one_allocation_and_never_returns_scratch(self):
        pool,b= o1.WorkspacePool(128),Backend()
        seen=[]
        for shape in [(2,1,8),(1,1,8),(2,2,8)]:
            self.assertIsNone(pool.execute(b,0,11,b.owner,shape,1024,lambda w:seen.append((root(w),w.shape))))
        self.assertEqual(len(b.allocations),1)
        self.assertTrue(all(r is b.allocations[0] for r,s in seen))
        self.assertEqual(pool.snapshot()['retained_bytes'],128)

    def test_different_streams_never_share_scratch(self):
        pool,b=o1.WorkspacePool(64),Backend()
        seen=[]
        for stream in [11,12,11,12]:
            pool.execute(b,0,stream,b.owner,(2,1,8),1024,lambda w:seen.append(root(w)))
        self.assertIs(seen[0],seen[2])
        self.assertIsNot(seen[0],seen[1])
        self.assertIsNot(seen[1],seen[3])
        self.assertEqual(pool.snapshot()['cached_devices'],1)

    def test_recycled_handle_different_owner_never_reuses_scratch(self):
        pool,b=o1.WorkspacePool(64),Backend()
        seen=[]
        for owner in [b.owner,object(),b.owner]:
            pool.execute(b,0,11,owner,(2,1,8),1024,lambda w:seen.append(root(w)))
        self.assertIs(seen[0],seen[2])
        self.assertIsNot(seen[0],seen[1])

    def test_device_isolation_and_hard_entry_bound(self):
        pool,b=o1.WorkspacePool(64,max_devices=2),Backend()
        seen=[]
        for device in [0,1,2,0]:
            pool.execute(b,device,11,b.owner,(2,1,8),1024,lambda w:seen.append(root(w)))
        self.assertIs(seen[0],seen[3])
        self.assertIsNot(seen[0],seen[1])
        self.assertEqual(pool.snapshot()['retained_bytes'],128)
        self.assertEqual(pool.snapshot()['temporary_calls'],1)

    def test_prefill_does_not_grow_or_replace_decode_cache(self):
        pool,b=o1.WorkspacePool(64),Backend()
        for shape in [(16,4192,4096),(2,1,8),(16,4192,4096),(2,1,8)]:
            pool.execute(b,0,11,b.owner,shape,o1.DEFAULT_WORKSPACE_CAP,lambda w:None)
        self.assertEqual(pool.snapshot()['retained_bytes'],64)
        self.assertEqual(pool.snapshot()['cached_allocations'],1)
        self.assertEqual(pool.snapshot()['temporary_calls'],2)

    def test_workspace_cap_precedes_allocation(self):
        pool,b=o1.WorkspacePool(64),Backend()
        for cap in [0,-1,63]:
            with self.assertRaises(RuntimeError):
                pool.execute(b,0,11,b.owner,(2,1,8),cap,lambda w:None)
        self.assertEqual(b.allocations,[])
        self.assertFalse(pool.snapshot()['poisoned'])

    def test_small_cap_prevents_larger_fixed_pool_allocation(self):
        pool,b=o1.WorkspacePool(128),Backend()
        pool.execute(b,0,11,b.owner,(2,1,8),64,lambda w:None)
        self.assertEqual(b.allocations[0].shape,(2,1,8))
        self.assertEqual(pool.snapshot()['cached_devices'],0)

    def test_invalid_pool_and_shapes_refused(self):
        for capacity in [0,-1,1,o1.MAX_POOL_BYTES+4,True]:
            with self.assertRaises(ValueError):
                o1.WorkspacePool(capacity)
        for count in [0,5,True]:
            with self.assertRaises(ValueError):
                o1.WorkspacePool(64,count)
        for shape in [(1,0,8),(1,1),(-1,1,8)]:
            with self.assertRaises(ValueError):
                o1.WorkspacePool(64).execute(Backend(),0,11,object(),shape,1024,lambda w:None)

    def test_failure_poison_refuses_further_reuse(self):
        pool,b=o1.WorkspacePool(64),Backend()
        def fail(w):
            raise RuntimeError('Partial launch accepted but reduction failed')
        with self.assertRaisesRegex(RuntimeError,'Partial launch'):
            pool.execute(b,0,11,b.owner,(2,1,8),1024,fail)
        with self.assertRaisesRegex(RuntimeError,'poisoned'):
            pool.execute(b,0,11,b.owner,(2,1,8),1024,lambda w:None)
        self.assertEqual(len(b.allocations),1)

    def test_fork_is_refused_before_lock_or_allocation(self):
        pool,b=o1.WorkspacePool(64),Backend()
        with patch.object(o1.os,'getpid',return_value=pool._pid+1):
            with self.assertRaisesRegex(RuntimeError,'fork'):
                pool.execute(b,0,11,b.owner,(2,1,8),1024,lambda w:None)
        self.assertFalse(b.allocations)

    def test_reentrant_submission_is_rejected_without_deadlock(self):
        pool,b=o1.WorkspacePool(64),Backend()
        def nested(w):
            pool.execute(b,0,11,b.owner,(2,1,8),1024,lambda w:None)
        with self.assertRaisesRegex(RuntimeError,'reentrant'):
            pool.execute(b,0,11,b.owner,(2,1,8),1024,nested)
        self.assertTrue(pool.snapshot()['poisoned'])

    def test_two_host_threads_cannot_interleave_partial_and_reduce_submission(self):
        pool,b=o1.WorkspacePool(64),Backend()
        entered,release,second_started=threading.Event(),threading.Event(),threading.Event()
        sequence=[]
        def first(w):
            sequence.append('A-partial')
            entered.set()
            if not release.wait(3):
                raise RuntimeError('test timeout')
            sequence.append('A-reduce')
        def second():
            second_started.set()
            pool.execute(b,0,11,b.owner,(2,1,8),1024,
                         lambda w:sequence.extend(['B-partial','B-reduce']))
        with ThreadPoolExecutor(2) as executor:
            a=executor.submit(pool.execute,b,0,11,b.owner,(2,1,8),1024,first)
            self.assertTrue(entered.wait(3))
            other=executor.submit(second)
            self.assertTrue(second_started.wait(3))
            self.assertEqual(sequence,['A-partial'])
            release.set()
            a.result(timeout=3)
            other.result(timeout=3)
        self.assertEqual(sequence,['A-partial','A-reduce','B-partial','B-reduce'])

    def test_async_same_stream_execution_order_protects_reused_storage(self):
        pool,b=o1.WorkspacePool(64),Backend()
        queue,outputs=[],[]
        for value in [7,13,29]:
            def submit(w,value=value):
                storage=root(w)
                queue.append(lambda:storage.data.update(value=value))
                queue.append(lambda:outputs.append(storage.data['value']))
            pool.execute(b,0,11,b.owner,(2,1,8),1024,submit)
        for job in queue:
            job()
        self.assertEqual(outputs,[7,13,29])

    def test_changed_routes_never_require_unwritten_stale_slots(self):
        pool,b=o1.WorkspacePool(128),Backend()
        observed=[]
        for active,value in [([0],7),([1],13),([0,1],29)]:
            def submit(w):
                data=root(w).data
                for slot in active:
                    data[slot]=value
                observed.append([data[slot] for slot in active])
            pool.execute(b,0,11,b.owner,(2,2,8),1024,submit)
        self.assertEqual(observed,[[7],[13],[29,29]])


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.backend=Backend()
        self.calls=[]
        self.loads=[]
        self.baseline=NS(ordered=lambda *args:'original-workspace',load_library=lambda:self.loads.append(True))
        self.stream=NS(cuda_stream=11)
        self.capture=False
        self.torch=NS(float32='float32',empty=lambda shape,**kw:self.backend.allocate(shape),
                      cuda=NS(device=lambda device:nullcontext(),
                              is_current_stream_capturing=lambda:self.capture,
                              default_stream=lambda device:NS(cuda_stream=11),
                              current_stream=lambda device:self.stream),
                      ops=NS(dsv4_splitk_prototype=NS(ordered=lambda *args:self.calls.append(args))))
        self.adapter=o1.ModelAdapter(self.baseline,lambda:self.torch,o1.WorkspacePool(64))
        device=NS(index=0)
        self.args=[NS(shape=(1,384)),object(),NS(shape=(6,8),is_cuda=True,device=device),
                   object(),object(),NS(numel=lambda:1),object(),object(),6,1]
        self.env={o1.FLAG:'1','VLLM_DSV4_MOE_DETERMINISTIC_SPLITK':'1',
                  'VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK':'1'}

    def test_default_off_delegates_with_no_torch_or_library_activity(self):
        self.adapter.torch_provider=lambda: self.fail('must not import torch')
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(self.adapter.ordered(*self.args),'original-workspace')
        self.assertFalse(self.calls or self.loads or self.backend.allocations)

    def test_exact_operator_arguments_and_identity_checks_on_each_call(self):
        with patch.dict(os.environ,self.env,clear=True):
            self.assertIsNone(self.adapter.ordered(*self.args))
            self.assertIsNone(self.adapter.ordered(*self.args))
        self.assertEqual(len(self.loads),2)
        self.assertEqual(len(self.calls),2)
        self.assertEqual(len(self.backend.allocations),1)
        self.assertEqual(self.calls[0][:8],tuple(self.args[:8]))
        self.assertEqual(self.calls[0][-2:],tuple(self.args[-2:]))
        self.assertEqual(self.calls[0][8].shape,(2,1,8))

    def test_capture_refused_without_scratch_allocation(self):
        self.capture=True
        with patch.dict(os.environ,self.env,clear=True),self.assertRaisesRegex(RuntimeError,'eager-only'):
            self.adapter.ordered(*self.args)
        self.assertFalse(self.backend.allocations)

    def test_missing_correction_selector_refused(self):
        for flag in ['VLLM_DSV4_MOE_DETERMINISTIC_SPLITK','VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK']:
            env=dict(self.env)
            env[flag]='0'
            with patch.dict(os.environ,env,clear=True),self.assertRaises(RuntimeError):
                self.adapter.ordered(*self.args)
        self.assertFalse(self.backend.allocations)

    def test_live_workspace_cap_is_not_cached_or_bypassed(self):
        with patch.dict(os.environ,self.env,clear=True):
            self.adapter.ordered(*self.args)
            with patch.dict(os.environ,{'DSV4_SPLITK_WORKSPACE_BYTE_CAP':'63'}),self.assertRaises(RuntimeError):
                self.adapter.ordered(*self.args)
        self.assertEqual(len(self.calls),1)

    def test_library_identity_failure_prevents_allocation(self):
        def fail():
            raise RuntimeError('library identity changed')
        self.baseline.load_library=fail
        with patch.dict(os.environ,self.env,clear=True),self.assertRaisesRegex(RuntimeError,'identity'):
            self.adapter.ordered(*self.args)
        self.assertFalse(self.backend.allocations)

    def test_custom_stream_never_cached_even_if_repeated(self):
        self.stream=NS(cuda_stream=99)
        with patch.dict(os.environ,self.env,clear=True):
            self.adapter.ordered(*self.args)
            self.adapter.ordered(*self.args)
        self.assertEqual(self.adapter.pool.snapshot()['retained_bytes'],0)
        self.assertEqual(len(self.backend.allocations),2)

    def test_default_stream_thread_recycling_cannot_reuse_owner(self):
        with patch.dict(os.environ,self.env,clear=True):
            self.adapter.ordered(*self.args)
            with ThreadPoolExecutor(1) as executor:
                executor.submit(self.adapter.ordered,*self.args).result(timeout=3)
            self.adapter.ordered(*self.args)
        stats=self.adapter.pool.snapshot()
        self.assertEqual(stats['pooled_calls'],2)
        self.assertEqual(stats['temporary_calls'],1)

    def test_model_only_guard_rejects_diagnostic_tensor_consumer_clearly(self):
        def model_helper():
            return entry(*self.args)
        entry=o1.model_only_entrypoint(self.adapter,model_helper.__code__)
        with patch.dict(os.environ,self.env,clear=True):
            self.assertIsNone(model_helper())
            with self.assertRaisesRegex(RuntimeError,'model-only adapter refuses diagnostic'):
                workspace=entry(*self.args)
                workspace.numel()

    def test_installed_model_entrypoint_rejects_selector_drift(self):
        def model_helper():
            return entry(*self.args)
        entry=o1.model_only_entrypoint(self.adapter,model_helper.__code__)
        with patch.dict(os.environ,{},clear=True),self.assertRaisesRegex(RuntimeError,'selector changed'):
            model_helper()

    def test_added_identity_wrapper_is_rejected_fail_closed(self):
        def wrapper(*args):
            return entry(*args)
        def model_helper():
            return wrapper(*self.args)
        entry=o1.model_only_entrypoint(self.adapter,model_helper.__code__)
        with patch.dict(os.environ,self.env,clear=True),self.assertRaisesRegex(RuntimeError,'model-only adapter'):
            model_helper()
        self.assertFalse(self.calls or self.loads)

    def test_frozen_model_helper_does_not_consume_loader_workspace(self):
        path=Path(__file__).parent/'runtime/vllm/model_executor/layers/fused_moe/experts/rdna2_mxfp4_moe.py'
        helper=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='_mxfp4_fp8_gemm_deterministic')
        parents={child:parent for parent in ast.walk(helper) for child in ast.iter_child_nodes(parent)}
        calls=[n for n in ast.walk(helper) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='ordered']
        self.assertEqual(len(calls),1)
        self.assertTrue(all(isinstance(parents[c],ast.Expr) for c in calls))

    def test_frozen_launches_use_same_current_stream_without_hidden_host_queue(self):
        path=Path(__file__).parent/'runtime/csrc/rocm/mxfp4_dot2_moe.cu'
        source=path.read_text()
        launch=source.split('void launch_moe_splitk_ordered(',1)[1].split('void moe_mxfp4_fp8_gemm_rdna2_ordered(',1)[0]
        exported=source.split('void moe_mxfp4_fp8_gemm_rdna2_ordered(',1)[1].split('#ifdef DSV4_SPLITK_STANDALONE',1)[0]
        self.assertEqual(launch.count('0, stream>>>'),2)
        self.assertIn('getCurrentCUDAStream()',exported)
        self.assertIn('OptionalCUDAGuard guard(device_of(a))',exported)
        for forbidden in ['StreamCreate','LaunchHostFunc','StreamWaitEvent','static ']:
            self.assertNotIn(forbidden,launch+exported)

    def test_install_refused_without_explicit_qualification_permission(self):
        with patch.dict(os.environ,self.env,clear=True),self.assertRaisesRegex(RuntimeError,'isolated'):
            o1.install_isolated()

    def test_import_performs_no_torch_or_gpu_import(self):
        source="""import sys
class RefuseGPU:
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'torch','triton','cupy','pyhip'}:
            raise RuntimeError('GPU import attempted: '+fullname)
sys.meta_path.insert(0,RefuseGPU())
import dsv4_splitk_o1
assert dsv4_splitk_o1._installed is None
"""
        result=subprocess.run([sys.executable,'-B','-c',source],cwd=Path(__file__).parent,
                              capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stderr)


if __name__=='__main__':
    unittest.main()
