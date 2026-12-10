"""Experimental CSR engine for unified RDA-means, same exact SSE delta objective.
Sparse Numba relocation kernel. No densification of input. NOTE: it is an
exploratory sparse kernel; full equivalence to v148 annealing schedule is NOT
claimed. Result snapshots are at fully completed steps, init included.
"""
from __future__ import annotations
import time
import numpy as np
from numba import njit
from scipy import sparse

@njit(cache=True)
def _stats(indptr, indices, values, labels, k, d):
    n = len(labels)
    sums = np.zeros((k,d),np.float64)
    counts = np.zeros(k,np.int64)
    xx = np.zeros(n,np.float64)
    for i in range(n):
        a = labels[i]
        counts[a] += 1
        for t in range(indptr[i],indptr[i+1]):
            h = indices[t]
            v = values[t]
            sums[a,h] += v
            xx[i] += v*v
    Q = np.zeros(k,np.float64)
    for a in range(k):
        for h in range(d):
            Q[a] += sums[a,h]*sums[a,h]
    return sums,counts,Q,xx

@njit(cache=True)
def _seed(seed):
    np.random.seed(int(seed)%2147483647)

@njit(cache=True)
def _relocate_block(indptr,idx,dat,xx,lab,S,N,Q,lo,hi,temp):
    k=len(N); moved=0; uphill=0
    for i in range(lo,hi):
        a=lab[i]
        if N[a]<=1:continue
        da=0.
        for u in range(indptr[i],indptr[i+1]):da += S[a,idx[u]]*dat[u]
        qnewa=Q[a]-2.*da+xx[i]
        # Basic assigned-cluster SSE difference; choose best single relocation.
        best=0.;besta=-1; bestqb=0.
        for b in range(k):
            if b==a:continue
            db=0.
            for u in range(indptr[i],indptr[i+1]):db += S[b,idx[u]]*dat[u]
            qnewb=Q[b]+2.*db+xx[i]
            delta=(Q[a]/N[a]+Q[b]/N[b]-qnewa/(N[a]-1.)-qnewb/(N[b]+1.))
            if besta<0 or delta<best:
                best=delta;besta=b;bestqb=qnewb
        if besta<0:continue
        accepted=(best< -1e-10)
        if not accepted and temp>0. and best>0.:
            accepted=np.random.random()<np.exp(-best/temp)
            if accepted:uphill+=1
        if accepted:
            b=besta
            for u in range(indptr[i],indptr[i+1]):
                h=idx[u];v=dat[u]
                S[a,h]-=v; S[b,h]+=v
            N[a]-=1;N[b]+=1;Q[a]=qnewa;Q[b]=bestqb;lab[i]=b
            moved+=1
    return moved,uphill

def _nearest(X, C, chunk=1024):
    C=np.asarray(C,np.float64)
    c2=np.einsum('ij,ij->i',C,C)
    lab=np.empty(X.shape[0],dtype=np.int32)
    for a in range(0,X.shape[0],chunk):
        b=min(X.shape[0],a+chunk)
        s=np.asarray(X[a:b] @ C.T)
        lab[a:b]=np.argmin(c2[None,:]-2.*s,axis=1).astype(np.int32)
    return lab

def score(X,C,chunk=2048):
    if C is None:return float('nan')
    C=np.asarray(C,dtype=np.float64)
    c2=np.einsum('ij,ij->i',C,C)
    total=0.;n=X.shape[0]
    for a in range(0,n,chunk):
        b=min(n,a+chunk)
        batch=X[a:b]
        dots=np.asarray(batch @ C.T)
        x2=np.asarray(batch.multiply(batch).sum(axis=1)).ravel() if sparse.issparse(batch) else np.einsum('ij,ij->i',batch,batch)
        total+=np.maximum(0.,(x2[:,None]+c2[None,:]-2.*dots).min(axis=1)).sum()
    return float(total/n)

def fit_path(X,k,seed,budgets,chunk=128,anneal=True):
    assert sparse.isspmatrix_csr(X)
    clock=time.perf_counter()  # count all method-specific dtype and CSR normalization
    X=X.astype(np.float64,copy=True)
    X.sum_duplicates();X.sort_indices()
    if not np.isfinite(X.data).all():raise ValueError('non-finite X')
    budgets=tuple(sorted(map(float,budgets)))
    elapsed=lambda:1000*(time.perf_counter()-clock)
    n,d=X.shape
    rng=np.random.default_rng(seed*1129+43)
    chosen=rng.choice(n,size=k,replace=False)
    start=X[chosen].toarray()
    lab=_nearest(X,start)
    S,N,Q,xx=_stats(X.indptr,X.indices,X.data,lab,k,d)
    # Deterministic empty-cluster repair, counted in timing.
    if np.any(N==0):
        for b in np.flatnonzero(N==0):
            a=int(np.argmax(N));i=int(np.flatnonzero(lab==a)[-1]);lab[i]=b
            N[a]-=1;N[b]+=1
        S,N,Q,xx=_stats(X.indptr,X.indices,X.data,lab,k,d)
    curr=float(xx.sum()-np.sum(Q/N))
    best=curr
    Cbest=(S/N[:,None]).copy()
    best_stage='initial'
    best_time=elapsed()
    events=[dict(time_ms=best_time,stage=best_stage,assigned_sse=best,centers=Cbest.copy())]
    # Annealing/heats are universal, not dataset-specific.
    heats=(0.,0.,0.,.25,.5,1.,.5,.25,0.,.5,1.,0.)
    scale=max(1e-12,curr/n*0.01)
    _seed(seed*97+31)
    cycle=0
    while elapsed()<budgets[-1]:
        temp=scale*heats[cycle%len(heats)] if anneal else 0.
        moved=0
        for lo in range(0,n,chunk):
            if elapsed()>=budgets[-1]:break
            hi=min(n,lo+chunk)
            x,_=_relocate_block(X.indptr,X.indices,X.data,xx,lab,S,N,Q,lo,hi,temp)
            moved+=x
            # Only use completed (not in-flight) relocation chunks.
            new=float(xx.sum()-np.sum(Q/N))
            if new<best-1e-9:
                best=new
                Cbest=(S/N[:,None]).copy()
                best_stage='anneal' if temp>0 else 'greedy'
                best_time=elapsed()
                events.append(dict(time_ms=best_time,stage=best_stage,assigned_sse=best,centers=Cbest.copy()))
        cycle+=1
        if moved==0 and cycle>=3:break
        if cycle>=100000:break
    result={}
    # At a deadline, only a fully stored best checkpoint may be used.
    for budget in budgets:
        e=None
        for candidate in events:
            if candidate['time_ms']<=budget:e=candidate
            else:break
        result[budget]=dict(ready=e is not None,
            time_ms=float(e['time_ms']) if e else float('nan'),
            centers=e['centers'] if e else None,
            stage=e['stage'] if e else 'N/A')
    return result,events

if __name__=='__main__':
    # Verify exact delta update versus full SSE recomputation for random CSR points.
    rng=np.random.default_rng(43)
    X=sparse.random(250,64,density=.07,format='csr',random_state=34,dtype=np.float64)
    X.data=rng.normal(size=X.nnz)
    X.sort_indices();X.sum_duplicates()
    C=X[rng.choice(250,8,replace=False)].toarray()
    L=_nearest(X,C)
    S,N,Q,xx=_stats(X.indptr,X.indices,X.data,L,8,64)
    for b in np.flatnonzero(N==0):
        a=int(np.argmax(N));i=int(np.flatnonzero(L==a)[-1]);L[i]=b
        N[a]-=1;N[b]+=1
    S,N,Q,xx=_stats(X.indptr,X.indices,X.data,L,8,64)
    assigned0=xx.sum()-np.sum(Q/N)
    _seed(11)
    _relocate_block(X.indptr,X.indices,X.data,xx,L,S,N,Q,0,250,0.)
    assigned1=xx.sum()-np.sum(Q/N)
    C1=S/N[:,None]
    assigned_direct=0.0
    for i in range(X.shape[0]):
        z=X.getrow(i).toarray().ravel()-C1[L[i]]
        assigned_direct+=float(z@z)
    assert np.isclose(assigned1,assigned_direct,rtol=1e-10,atol=1e-8)
    assert assigned1<=assigned0+1e-8
    print('CSR EXACT SSE DELTA CHECK PASSED',assigned0,assigned1)
