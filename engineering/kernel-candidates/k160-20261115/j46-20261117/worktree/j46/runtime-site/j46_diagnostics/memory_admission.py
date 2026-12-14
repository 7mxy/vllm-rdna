"""Evidence-backed diagnostic capacity lease; no model tensors or arithmetic changed."""
import ctypes
import json
import os
from pathlib import Path
import time

BUDGET=32*1024**2
PAIRS=384
class UnsafeMemory(RuntimeError): pass
class TelemetryUnavailable(ValueError): pass


def views(torch):
    started=time.time()
    device=torch.cuda.current_device()
    api_free,api_total=torch.cuda.mem_get_info(device)
    paths={line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
           if 'libamdhip64.so' in line and line.split()[-1].startswith('/')}
    if len(paths)!=1: raise TelemetryUnavailable('Cannot identify single loaded HIP runtime')
    path=paths.pop();lib=ctypes.CDLL(path)
    native_device=ctypes.c_int();free=ctypes.c_size_t();total=ctypes.c_size_t();pci=ctypes.create_string_buffer(64)
    for name,args,types_ in (
        ('hipGetDevice',(ctypes.byref(native_device),),[ctypes.POINTER(ctypes.c_int)]),
        ('hipMemGetInfo',(ctypes.byref(free),ctypes.byref(total)),[ctypes.POINTER(ctypes.c_size_t)]*2),
        ('hipDeviceGetPCIBusId',(pci,64,device),[ctypes.POINTER(ctypes.c_char),ctypes.c_int,ctypes.c_int])):
        fn=getattr(lib,name);fn.argtypes=types_;fn.restype=ctypes.c_int
        status=fn(*args)
        if status: raise UnsafeMemory(f'HIP telemetry API{name} failed:{status}')
    if native_device.value!=device: raise TelemetryUnavailable('Torch/HIP current-device mismatch')
    bdf=pci.value.decode().lower();bdf=bdf if bdf.count(':')==2 else '0000:'+bdf
    root=Path('/sys/bus/pci/devices')/bdf
    def value(name): return int((root/name).read_text())
    vram_total,vram_used=value('mem_info_vram_total'),value('mem_info_vram_used')
    stats=torch.cuda.memory_stats(device)
    return dict(query_started_unix=started,timestamp_unix=time.time(),pid=os.getpid(),device=device,native_device=native_device.value,
        pci=bdf,device_name=torch.cuda.get_device_name(device),loaded_hip_library=path,
        torch_runtime_free_bytes=int(api_free),torch_runtime_total_bytes=int(api_total),
        native_hip_free_bytes=free.value,native_hip_total_bytes=total.value,
        sysfs_vram_total_bytes=vram_total,sysfs_vram_used_bytes=vram_used,sysfs_vram_free_bytes=vram_total-vram_used,
        sysfs_gtt_total_bytes=value('mem_info_gtt_total'),sysfs_gtt_used_bytes=value('mem_info_gtt_used'),
        allocated_bytes=torch.cuda.memory_allocated(device),reserved_bytes=torch.cuda.memory_reserved(device),
        active_bytes=stats.get('active_bytes.all.current'),inactive_split_bytes=stats.get('inactive_split_bytes.all.current'),
        hip_hidden_free_environment=os.environ.get('HIP_HIDDEN_FREE_MEM','UNSET_RUNTIME_DEFAULT'),
        note='Runtime global-free, sysfs VRAM/GTT, and private caching-allocator reserves are distinct views. Unused reserved bytes alone are not an allocation proof.')


def decision(before,after,allocated,pool_ready,budget=BUDGET):
    if before['pci']!=after['pci'] or before['device']!=after['device']:
        raise TelemetryUnavailable('Device mapping changed during probe')
    if min(before['sysfs_vram_free_bytes'],after['sysfs_vram_free_bytes'])<budget:
        raise UnsafeMemory('Physical driver margin below retained safety budget')
    if not allocated or not pool_ready: raise UnsafeMemory('Diagnostic capacity/event pool not demonstrated')
    return dict(admitted=True,minimum_capacity_bytes=budget,actual_allocation_proven=True,event_pool_initialized=True,
        old_guard_would_admit=before['torch_runtime_free_bytes']>=budget,
        correction='Require demonstrated32MiB allocation plus initialized events and32MiB physical margin; do not confuse runtime global-free with allocator-reusable capacity')


class Capacity:
    def __init__(self,torch,view_fn=None):
        self.torch=torch;self.view_fn=view_fn or (lambda:views(torch));self.pool=[]
        self.ready=False;self.retained=0;self.seen=set();self.last=None
    def prepare(self):
        started=time.perf_counter();record=dict(status='PROBING',budget_bytes=BUDGET,event_pairs=PAIRS+1)
        lease=None
        try:
            record['before_sync']=self.view_fn()
            record['old_guard_before_sync_would_admit']=record['before_sync']['torch_runtime_free_bytes']>=BUDGET
            self.torch.cuda.synchronize()
            before=self.view_fn();record['before_allocation']=before
            if before['sysfs_vram_free_bytes']<BUDGET: raise UnsafeMemory('Insufficient physical margin before probe')
            lease=self.torch.empty(BUDGET,dtype=self.torch.uint8,device=self.torch.cuda.current_device())
            # Touch each64KiB page, not32MiB of cache pollution. Diagnostic bytes only.
            lease[::65536].zero_()
            if not self.pool:
                for _ in range(PAIRS+1):
                    a,b=self.torch.cuda.Event(enable_timing=True),self.torch.cuda.Event(enable_timing=True)
                    a.record();b.record();self.pool.append((a,b))
            self.torch.cuda.synchronize()
            after=self.view_fn();record['after_allocation_and_events']=after
            record['decision']=decision(before,after,lease.numel()==BUDGET,len(self.pool)==PAIRS+1)
            del lease;lease=None
            self.torch.cuda.synchronize()
            record['after_lease_release']=self.view_fn()
            self.ready=True;self.retained=0;self.seen=set()
            record['status']='ADMITTED'
            return record
        except self.torch.OutOfMemoryError as exc:
            record.update(status='UNSAFE_OOM',unsafe=True,failure_class='unsafe_memory',error=repr(exc));raise UnsafeMemory('Actual diagnostic allocation OOM') from exc
        except Exception as exc:
            record.update(status='REJECTED',unsafe=isinstance(exc,UnsafeMemory),
                          failure_class='unsafe_memory' if isinstance(exc,UnsafeMemory) else 'memory_accounting',error=repr(exc));raise
        finally:
            if lease is not None: del lease
            record['probe_host_ms']=(time.perf_counter()-started)*1000
            self.last=record
    def pair(self,index):
        if not self.ready or not 0<=index<=PAIRS: raise UnsafeMemory('Unprepared event pool')
        return self.pool[index]
    def claim(self,tensors):
        extra=0;keys=[]
        for tensor in tensors:
            key=(tensor.data_ptr(),tensor.numel()*tensor.element_size())
            if key not in self.seen and key not in keys: extra+=key[1];keys.append(key)
        if self.retained+extra>BUDGET: return False
        self.retained+=extra;self.seen.update(keys)
        return True
