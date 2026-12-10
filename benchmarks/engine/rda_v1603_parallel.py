"""v160.3 experimental CSR parallel-path patch for the v159/v158 RDA engine.

Safe speculative row-wise dot products: scan only the no-relocation prefix under an
immutable S/N/Q snapshot, then delegate the remaining order to the ORIGINAL exact
sequential Hartigan kernel. The first potential relocation is always delegated.
Parallel inverted-index rebuild preserves linked list order and exact entries.
DO NOT confuse this experimental path with a validated v160.2 patch.
"""
import time
import numpy as np
from numba import njit, prange, get_thread_id

# Slightly conservative guard for numerically borderline SSE improvements:
POTENTIAL_MARGIN = 1e-9

@njit(parallel=True, cache=True)
def parallel_index_from_sums(S, k, d):
    head=np.full(d,-1,np.int32)
    nex=np.full(d*k,-1,np.int32)
    prv=np.full(d*k,-1,np.int32)
    tids=np.zeros(d,np.int32)
    for h in prange(d):
        tids[h]=get_thread_id()
        for j in range(k):
            node=h*k+j
            if S[node] != 0.0:
                old=head[h]
                nex[node]=old
                if old>=0:
                    prv[old]=node
                head[h]=node
    return head,nex,prv,tids

@njit(parallel=True, cache=True)
def parallel_candidate_dots(indptr,indices,data,order,S,k):
    """Full K exact inner products on immutable centroid sums; rows parallel."""
    m=len(order)
    dots=np.zeros((m,k),dtype=np.float64)
    tids=np.zeros(m,np.int32)
    for t in prange(m):
        tids[t]=get_thread_id()
        i=order[t]
        for p in range(indptr[i],indptr[i+1]):
            h=indices[p]*k
            v=data[p]
            for j in range(k):
                dots[t,j]+=v*S[h+j]
    return dots,tids

@njit(cache=True)
def _first_possible_relocation(order,labels,N,Q,xx,dots,k,guard):
    """Skip ONLY a no-move prefix. All potential moves use original live kernel.

    Conservative threshold avoids skipping near-ties affected by FP rounding.
    """
    for t in range(len(order)):
        i=int(order[t]);a=int(labels[i])
        if N[a]<=1:
            continue
        na=N[a]
        da=dots[t,a]
        rem=na/(na-1.)*max(0.,xx[i]+Q[a]/(na*na)-2.*da/na)
        for b in range(k):
            if b==a or N[b]==0:
                continue
            nb=N[b]
            db=dots[t,b]
            cost=nb/(nb+1.)*max(0.,xx[i]+Q[b]/(nb*nb)-2.*db/nb)
            delta=cost-rem
            if delta < guard:
                return t
    return len(order)

class ParallelPatch:
    def __init__(self,engine,threads):
        self.engine=engine
        self.threads=int(threads)
        self.old_index=engine._index_from_sums
        self.old_epoch=engine.indexed_hartigan_epoch
        self.reset()
    def reset(self):
        self.stat=dict(parallel_index_calls=0,parallel_batch_calls=0,
            parallel_candidate_rows=0,prefetch_skipped_rows=0,serial_fallback_rows=0,
            index_parallel_ms=0.,candidate_parallel_ms=0.,
            index_unique_worker_ids=set(),candidate_unique_worker_ids=set())
    def index(self,S,k,d):
        start=time.perf_counter()
        h,n,p,tids=parallel_index_from_sums(S,k,d)
        self.stat['index_parallel_ms']+=(time.perf_counter()-start)*1000.
        self.stat['parallel_index_calls']+=1
        self.stat['index_unique_worker_ids'].update(map(int,np.unique(tids)))
        return h,n,p
    def epoch(self,indptr,indices,data,order,labels,S,counts,Q,xx,k,head,nex,prv):
        if not len(order):return 0
        start=time.perf_counter()
        dots,tids=parallel_candidate_dots(indptr,indices,data,order,S,k)
        self.stat['candidate_parallel_ms']+=(time.perf_counter()-start)*1000.
        self.stat['parallel_batch_calls']+=1
        self.stat['parallel_candidate_rows']+=len(order)
        self.stat['candidate_unique_worker_ids'].update(map(int,np.unique(tids)))
        start_index=int(_first_possible_relocation(order,labels,counts,Q,xx,dots,k,guard=1e-9))
        self.stat['prefetch_skipped_rows']+=start_index
        self.stat['serial_fallback_rows']+=len(order)-start_index
        if start_index>=len(order):return 0
        return self.old_epoch(indptr,indices,data,order[start_index:],labels,S,counts,Q,xx,k,head,nex,prv)
    def activate(self):
        self.engine._index_from_sums=self.index
        self.engine.indexed_hartigan_epoch=self.epoch
    def deactivate(self):
        self.engine._index_from_sums=self.old_index
        self.engine.indexed_hartigan_epoch=self.old_epoch
    def report(self):
        return {k:(sorted(v) if isinstance(v,set) else v) for k,v in self.stat.items()}
