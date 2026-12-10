"""GPU-P1 experimental CUDA offload for the frozen v159/v160.3 CSR RDA engine.

Parallel work ONLY: inverted-index construction and speculative, read-only
candidate dot products. Exact original CPU Hartigan relocation, Metropolis,
annealing, stopping and SSE state remain untouched. A full-K GPU screen may
only skip a *certified no-move prefix*; the first possible move and everything
following it use the original sequential kernel.

This is a HYBRID CPU+GPU approach, not a fully GPU-resident clustering engine.
"""
from __future__ import annotations
import time
import numpy as np
from numba import njit

CUDA_SRC = r'''
// Header-free CUDA source (NVRTC / Colab).
extern "C" __global__
void make_index(const double *S, int k, int d, int *head, int *nex, int *prv) {
    int h = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (h >= d) return;
    int first = -1;
    for (int j = 0; j < k; ++j) {
        int node = h*k + j;
        nex[node] = -1;
        prv[node] = -1;
        if (S[node] != 0.0) {
            nex[node] = first;
            if (first >= 0) prv[first] = node;
            first = node;
        }
    }
    head[h] = first;
}

extern "C" __global__
void candidate_dot_full_k(const int *indptr, const int *indices,
    const double *data, const int *order, const double *S,
    int k, int m, double *dots, double *abs_sums) {
    int gid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (gid >= m*k) return;
    int t = gid/k;
    int j = gid - t*k;
    int i = order[t];
    double dot = 0.0;
    double absv = 0.0;
    for (int p = indptr[i]; p < indptr[i+1]; ++p) {
        double term = data[p]*S[indices[p]*k+j];
        dot += term;
        absv += (term < 0.0 ? -term : term);
    }
    dots[gid] = dot;
    abs_sums[gid] = absv;
}
'''

# The GPU is a read-only speculative screen; the original exact update kernel
# remains the sole authority for decisions and moves. Near decisions ALWAYS
# fall back to original code. Include an FP rounding bound for dot products.
@njit(cache=True)
def certified_no_move_prefix(indptr, order, labels, N, Q, xx, dots, abs_sums, k):
    machine_epsilon = 2.220446049250313e-16
    for t in range(len(order)):
        i = int(order[t]); a = int(labels[i]); na = int(N[a])
        if na <= 1:
            continue
        m = indptr[i+1] - indptr[i]
        gamma = float(m)*machine_epsilon / max(1.0-float(m)*machine_epsilon,0.5)
        dot_a = dots[t,a]
        rem = na/(na-1.)*max(0.,xx[i]+Q[a]/(na*na)-2.*dot_a/na)
        dot_a_err = 4.*gamma*abs_sums[t,a]
        rem_err = 2.*dot_a_err/(na-1.)
        for b in range(k):
            if b == a or N[b] == 0:
                continue
            nb = int(N[b]); dot_b = dots[t,b]
            cost = nb/(nb+1.)*max(0.,xx[i]+Q[b]/(nb*nb)-2.*dot_b/nb)
            delta = cost - rem
            dot_b_err = 4.*gamma*abs_sums[t,b]
            cost_err = 2.*dot_b_err/(nb+1.)
            numeric_guard = 1.e-9*(1. + abs(rem) + abs(cost))
            if (not np.isfinite(delta)) or delta <= rem_err+cost_err+numeric_guard:
                return t
    return len(order)


class GPUParallelPatch:
    """Offload selected PURE parallel operations; preserve CPU relocation.

    CuPy import and GPU context creation are explicit and never silently fall
    back to CPU. Dataset and S transfers are included in algorithm time.
    """
    def __init__(self, engine, *, index_gpu=True, candidate_gpu=True):
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() <= 0:
            raise RuntimeError('CUDA device unavailable; enable a Colab GPU runtime')
        self.cp = cp
        self.engine = engine
        self.index_gpu = bool(index_gpu)
        self.candidate_gpu = bool(candidate_gpu)
        self.orig_index = engine._index_from_sums
        self.orig_epoch = engine.indexed_hartigan_epoch
        self.kernel_index = cp.RawKernel(CUDA_SRC,'make_index',options=('--std=c++11','--fmad=false'))
        self.kernel_candidate = cp.RawKernel(CUDA_SRC,'candidate_dot_full_k',options=('--std=c++11','--fmad=false'))
        self._csr_key = None
        self._csr = None
        self._S_gpu = None
        self.reset()

    def warmup(self):
        cp=self.cp
        S=np.array([1.,0.,-2.,4.,2.,0.,0.,3.],dtype=np.float64)
        self.index(S,2,4,force_gpu=True)
        indptr=np.array([0,2,3,5],dtype=np.int32)
        ix=np.array([0,3,2,1,2],dtype=np.int32)
        data=np.array([1.,-1.,2.,3.,-2.],dtype=np.float64)
        order=np.array([0,1,2],dtype=np.int32)
        self.full_dots(indptr,ix,data,order,S,2)
        cp.cuda.Stream.null.synchronize()
        # First call compiles the safe-prefix Numba CPU function as well.
        certified_no_move_prefix(indptr,order,np.array([0,1,0],np.int32),
            np.array([2,1],np.int64),np.array([1.,2.]),
            np.array([1.,2.,3.]),np.zeros((3,2)),np.zeros((3,2)),2)
        self.reset()
        self._csr_key=None;self._csr=None;self._S_gpu=None

    def reset(self):
        self.stats=dict(gpu_index_calls=0,gpu_candidate_calls=0,
                        candidate_rows=0,certified_skip_rows=0,original_fallback_rows=0,
                        gpu_index_wall_ms=0.,gpu_index_kernel_ms=0.,
                        gpu_candidate_wall_ms=0.,gpu_candidate_kernel_ms=0.,
                        gpu_csr_uploads=0)
        self._csr_key=None;self._csr=None;self._S_gpu=None

    def _gpu_launch(self,kernel,grid,block,args):
        cp=self.cp
        start=cp.cuda.Event();stop=cp.cuda.Event()
        start.record()
        kernel(grid,block,args)
        stop.record();stop.synchronize()
        return float(cp.cuda.get_elapsed_time(start,stop))

    def index(self,S,k,d,force_gpu=False):
        if not self.index_gpu and not force_gpu:
            return self.orig_index(S,k,d)
        cp=self.cp;t0=time.perf_counter()
        s_dev=cp.asarray(np.ascontiguousarray(S,dtype=np.float64))
        dh=cp.empty(d,dtype=cp.int32)
        dn=cp.empty(d*k,dtype=cp.int32)
        dp=cp.empty(d*k,dtype=cp.int32)
        ker=self._gpu_launch(self.kernel_index,((d+127)//128,),(128,),
                             (s_dev,np.int32(k),np.int32(d),dh,dn,dp))
        head,nex,prv=cp.asnumpy(dh),cp.asnumpy(dn),cp.asnumpy(dp)
        self.stats['gpu_index_calls']+=1
        self.stats['gpu_index_kernel_ms']+=ker
        self.stats['gpu_index_wall_ms']+=(time.perf_counter()-t0)*1000.
        return head,nex,prv

    def _upload_csr(self,indptr,indices,data):
        # The fit routine canonicalizes/copies X for each run; upload this exact
        # canonical array only when it changes, not for every proposal block.
        cp=self.cp
        key=(id(indptr),id(indices),id(data),len(indptr),len(data))
        if self._csr_key != key:
            self._csr=(cp.asarray(np.ascontiguousarray(indptr,dtype=np.int32)),
                       cp.asarray(np.ascontiguousarray(indices,dtype=np.int32)),
                       cp.asarray(np.ascontiguousarray(data,dtype=np.float64)))
            self._csr_key=key
            self.stats['gpu_csr_uploads']+=1

    def full_dots(self,indptr,indices,data,order,S,k):
        cp=self.cp;t0=time.perf_counter()
        self._upload_csr(indptr,indices,data)
        m=len(order)
        o_dev=cp.asarray(np.ascontiguousarray(order,dtype=np.int32))
        if self._S_gpu is None or self._S_gpu.size!=len(S):
            self._S_gpu=cp.empty(len(S),dtype=cp.float64)
        self._S_gpu.set(np.ascontiguousarray(S,dtype=np.float64))
        dot_dev=cp.empty((m,k),dtype=cp.float64)
        abs_dev=cp.empty((m,k),dtype=cp.float64)
        ker=self._gpu_launch(self.kernel_candidate,((m*k+127)//128,),(128,),
            (*self._csr,o_dev,self._S_gpu,np.int32(k),np.int32(m),dot_dev,abs_dev))
        dots=cp.asnumpy(dot_dev)
        abs_sums=cp.asnumpy(abs_dev)
        self.stats['gpu_candidate_calls']+=1
        self.stats['candidate_rows']+=m
        self.stats['gpu_candidate_kernel_ms']+=ker
        self.stats['gpu_candidate_wall_ms']+=(time.perf_counter()-t0)*1000.
        return dots,abs_sums

    def epoch(self,indptr,indices,data,order,labels,S,counts,Q,xx,k,head,nex,prv):
        if not self.candidate_gpu or len(order)==0:
            return self.orig_epoch(indptr,indices,data,order,labels,S,counts,Q,xx,k,head,nex,prv)
        dots,abs_sums=self.full_dots(indptr,indices,data,order,S,k)
        first=int(certified_no_move_prefix(indptr,order,labels,counts,Q,xx,
                                           dots,abs_sums,k))
        self.stats['certified_skip_rows']+=first
        self.stats['original_fallback_rows']+=len(order)-first
        if first==len(order):
            return 0
        return self.orig_epoch(indptr,indices,data,order[first:],labels,S,counts,Q,xx,k,head,nex,prv)

    def activate(self):
        self.engine._index_from_sums = self.index if self.index_gpu else self.orig_index
        self.engine.indexed_hartigan_epoch = self.epoch if self.candidate_gpu else self.orig_epoch

    def deactivate(self):
        self.engine._index_from_sums = self.orig_index
        self.engine.indexed_hartigan_epoch = self.orig_epoch

    def report(self):
        return dict(self.stats)
