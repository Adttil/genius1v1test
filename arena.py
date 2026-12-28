"""One owner per native game batch. Training labels have a separate, optional buffer."""
import ctypes as C
from pathlib import Path
import tomllib
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
CODE=tomllib.loads((ROOT/'assets/linnea.toml').read_text('utf-8-sig'))['deck'][0]['share_code'].encode()
dll=C.CDLL(str(ROOT/'arena.dll'))
ptr=C.c_void_p
dll.batch_start.argtypes=[C.c_char_p,ptr,C.c_size_t,C.c_int]
dll.batch_start.restype=ptr
dll.observe.argtypes=[ptr]*12
dll.advance.argtypes=[ptr,ptr]
dll.release.argtypes=[ptr]
dll.release.restype=None
if hasattr(dll,'branch'):
    dll.branch.argtypes=[ptr,ptr,ptr,C.c_size_t,ptr]
    dll.extras.argtypes=[ptr,C.c_size_t,ptr]
    dll.extras.restype=None
    dll.branch.restype=ptr

class Arena:
    def __init__(self,seeds,legacy=False,train=False,device='cpu',native=None):
        seeds=np.ascontiguousarray(seeds,dtype=np.uint32)
        self.n=len(seeds)
        self.handle=native or dll.batch_start(CODE,seeds.ctypes.data,self.n,int(legacy))
        def buf(w,integer=False):
            return torch.zeros((self.n,w),dtype=torch.int32 if integer else torch.float32,pin_memory=device=='cuda')
        self.meta=np.empty((self.n,5),np.int32)
        self.data=[buf(2448),buf(96,True),buf(24,True),buf(122),buf(30,True),buf(30)]
        self.truth=buf(26,True) if train else None
        self.old=[buf(2436),buf(96,True),buf(24,True)] if legacy else []
        self.args=[self.meta.ctypes.data,*[b.data_ptr() if b is not None else None for b in
                    [*self.data,self.truth,*(self.old or [None]*3)]]]
    def observe(self):
        count=dll.observe(self.handle,*self.args)
        if count<0:raise RuntimeError(f'engine mismatch or turn limit {count}')
        return count
    def advance(self,a):
        act=np.ascontiguousarray(a,dtype=np.int32)
        assert act.shape==(self.n,)
        code=dll.advance(self.handle,act.ctypes.data)
        if code:raise RuntimeError(f'illegal move at row {-code-1}')
    def candidates(self,indices):
        out=np.zeros((len(indices),24),np.int32)
        for j,i in enumerate(indices):
            assert 0<=i<self.n
            dll.extras(self.handle,int(i),out[j].ctypes.data)
        return out
    def branch(self,indices,seeds,device,targets=None):
        ix=np.ascontiguousarray(indices,dtype=np.int32)
        seeds=np.ascontiguousarray(seeds,dtype=np.uint32)
        assert len(ix)==len(seeds) and ix.min()>=0 and ix.max()<self.n
        labels=None
        if targets is not None:
            labels=np.ascontiguousarray(targets,dtype=np.int32)
            assert labels.shape==(len(ix),26)
        h=dll.branch(self.handle,ix.ctypes.data,seeds.ctypes.data,len(ix),None if labels is None else labels.ctypes.data)
        if not h:raise ValueError('inconsistent root or legal actions in sampled worlds')
        return Arena(seeds,device=device,native=h,train=True)
    def __enter__(self):return self
    def __exit__(self,*_):
        if self.handle:dll.release(self.handle)
        self.handle=None
