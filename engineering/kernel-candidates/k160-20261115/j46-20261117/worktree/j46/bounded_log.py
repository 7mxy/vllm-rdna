"""Byte-bounded rotated logs; does not alter process file/shared-memory limits."""
from pathlib import Path
import threading


class RotatedWriter:
    def __init__(self,path,limit=16*1024**2):
        self.path=Path(path);self.limit=limit;self.total=0;self.rotations=0
        if limit<=0: raise ValueError("Positive log budget required")
        self.file=self.path.open("xb");self.size=0
    def write(self,data):
        while data:
            if self.size==self.limit:
                self.file.close()
                backup=self.path.with_name(self.path.name+".1")
                backup.unlink(missing_ok=True)
                self.path.replace(backup)
                self.file=self.path.open("xb");self.size=0;self.rotations+=1
            chunk=data[:self.limit-self.size]
            self.file.write(chunk);self.file.flush()
            self.size+=len(chunk);self.total+=len(chunk);data=data[len(chunk):]
    def close(self): self.file.close()


class BoundedLog:
    def __init__(self,pipe,path,limit=16*1024**2):
        self.pipe=pipe;self.writer=RotatedWriter(path,limit);self.error=None
        self.thread=threading.Thread(target=self.drain,daemon=True)
    def drain(self):
        try:
            while True:
                chunk=self.pipe.read(8192)
                if not chunk: break
                self.writer.write(chunk)
        except Exception as exc: self.error=repr(exc)
        finally: self.writer.close()
    def start(self): self.thread.start();return self
    def close(self):
        self.thread.join(timeout=10)
        if self.thread.is_alive(): raise RuntimeError("Owned log pipe did not close")
        self.pipe.close()
        if self.error: raise RuntimeError("Log drain failed: "+self.error)
        return dict(total_bytes=self.writer.total,rotations=self.writer.rotations,
            chunk_limit=self.writer.limit,max_retained_bytes=2*self.writer.limit)
