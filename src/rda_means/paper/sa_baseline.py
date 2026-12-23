"""Provisional single-object relocation SA (not a verified 1991 replication).
Same proposals, acceptance, cooling and best-state policy in both kernels.
Reference recomputes affected clusters; Delta uses exact sufficient statistics.
"""
import time, math
import numpy as np
from numba import njit
from scipy import sparse
from rda_means._engine.rda_matched_init_v157 import shared_centers,hash_centers
from rda_means._engine.rda_sparse import _nearest
from rda_means._engine.cbi_random_init_v150 import prep_one

@njit(cache=True)
def addrow(i, vec, sign, data, ind, ptr, d, csr):
    if csr:
        for j in range(ptr[i],ptr[i+1]): vec[ind[j]] += sign*data[j]
    else:
        for j in range(d): vec[j] += sign*data[i*d+j]

@njit(cache=True)
def init_stats(data,ind,ptr,lab,k,d,csr):
    S=np.zeros((k,d)); N=np.zeros(k,np.int64); xx=np.zeros(len(lab))
    for i in range(len(lab)):
        a=lab[i]; N[a]+=1; addrow(i,S[a],1.,data,ind,ptr,d,csr)
        lo=ptr[i] if csr else i*d; hi=ptr[i+1] if csr else (i+1)*d
        for j in range(lo,hi): xx[i]+=data[j]*data[j]
    Q=np.zeros(k)
    for a in range(k): Q[a]=np.dot(S[a],S[a])
    return S,N,Q,xx

@njit(cache=True)
def proposal_delta(i,a,b,S,N,Q,xx,data,ind,ptr,d,csr):
    da=0.;db=0.
    lo=ptr[i] if csr else i*d; hi=ptr[i+1] if csr else (i+1)*d
    for j in range(lo,hi):
        h=ind[j] if csr else j-lo
        da+=S[a,h]*data[j];db+=S[b,h]*data[j]
    qa=Q[a]-2*da+xx[i];qb=Q[b]+2*db+xx[i]
    delta=Q[a]/N[a]+Q[b]/N[b]-qa/(N[a]-1)-qb/(N[b]+1)
    return delta,qa,qb

@njit(cache=True)
def reference_sums(i,a,b,lab,data,ind,ptr,d,csr):
    sa=np.zeros(d);sb=np.zeros(d)
    for j in range(len(lab)):
        c=b if j==i else lab[j]
        if c==a: addrow(j,sa,1.,data,ind,ptr,d,csr)
        elif c==b: addrow(j,sb,1.,data,ind,ptr,d,csr)
    return sa,sb

@njit(cache=True)
def block(data,ind,ptr,lab,S,N,Q,xx,bestC,best,cur,rows,dests,uniforms,T,csr,reference):
    k,d=S.shape;accepted=0;uphill=0;improved=0
    for j in range(len(rows)):
        i=rows[j];a=lab[i];b=dests[j]+(dests[j]>=a)
        if N[a]<=1: continue  # no empty clusters
        if reference:
            sa,sb=reference_sums(i,a,b,lab,data,ind,ptr,d,csr)
            qa=np.dot(sa,sa);qb=np.dot(sb,sb)
            delta=Q[a]/N[a]+Q[b]/N[b]-qa/(N[a]-1)-qb/(N[b]+1)
        else:
            delta,qa,qb=proposal_delta(i,a,b,S,N,Q,xx,data,ind,ptr,d,csr)
        if delta<=0. or (T>0 and math.log(max(uniforms[j],1e-300)) < -delta/T):
            if reference: S[a]=sa;S[b]=sb
            else:
                addrow(i,S[a],-1.,data,ind,ptr,d,csr);addrow(i,S[b],1.,data,ind,ptr,d,csr)
            Q[a]=qa;Q[b]=qb;N[a]-=1;N[b]+=1;lab[i]=b;cur+=delta;accepted+=1
            uphill+=int(delta>0.)
            if cur<best-1e-10:
                best=cur;improved+=1
                for c in range(k): bestC[c]=S[c]/N[c]
    return best,cur,accepted,uphill,improved

@njit(cache=True)
def calibrate(data,ind,ptr,lab,S,N,Q,xx,rows,dests,csr):
    values=np.empty(len(rows));m=0
    for j in range(len(rows)):
        i=rows[j];a=lab[i];b=dests[j]+(dests[j]>=a)
        if N[a]<=1:continue
        v,_,_=proposal_delta(i,a,b,S,N,Q,xx,data,ind,ptr,S.shape[1],csr)
        if v>1e-12:values[m]=v;m+=1
    return np.median(values[:m]) if m else 0.

def repaired_labels(X,C,k,seed):
    if sparse.issparse(X):
        lab=_nearest(X,C)
        ct=np.bincount(lab,minlength=k)
        for b in np.flatnonzero(ct==0):
            a=int(np.argmax(ct));i=int(np.flatnonzero(lab==a)[-1]);lab[i]=b;ct[a]-=1;ct[b]+=1
        return np.ascontiguousarray(lab,np.int32)
    # Exact same preprocessing routine as frozen dense engine (f32 initial assignment).
    state,_,_=prep_one(X,[np.ascontiguousarray(C,np.float32)],[seed*193], 'random_single')
    return state[3].copy()

def prepare(X,k,seed,kind):
    csr=sparse.issparse(X)
    if csr:
        X=X.astype(np.float64,copy=True);X.sum_duplicates();X.sort_indices()
    C=shared_centers(X,k,seed,kind);lab=repaired_labels(X,C,k,seed)
    if csr: data=np.ascontiguousarray(X.data,np.float64);ind=np.ascontiguousarray(X.indices,np.int32);ptr=np.ascontiguousarray(X.indptr,np.int64)
    else: data=np.ascontiguousarray(X,np.float64).ravel();ind=np.empty(0,np.int32);ptr=np.empty(0,np.int64)
    S,N,Q,xx=init_stats(data,ind,ptr,lab,k,X.shape[1],csr)
    return data,ind,ptr,lab,S,N,Q,xx,csr,hash_centers(C)

def fit_sa(X,k,seed,kind,budgets,reference=False,alpha=.95,accept0=.8,sweep_factor=1.,temperature_floor=1e-6):
    tick=time.perf_counter(); elapsed=lambda:1000*(time.perf_counter()-tick)
    budgets=tuple(sorted(map(float,budgets)))
    data,ind,ptr,lab,S,N,Q,xx,csr,h=prepare(X,k,seed,kind)
    import hashlib
    label_hash=hashlib.sha256(lab.tobytes()).hexdigest()
    n=len(lab);rng=np.random.default_rng(seed*193+4907)
    cr=rng.integers(n,size=256);cd=rng.integers(k-1,size=256)
    scale=calibrate(data,ind,ptr,lab,S,N,Q,xx,cr,cd,csr)
    cur=float(xx.sum()-np.sum(Q/N));best=cur; bestC=S/N[:,None]
    T0=max(scale,-0.0,cur/n*1e-6,1e-12)/(-math.log(accept0))
    snapshots={b:dict(ready=False,time_ms=None,centers=None,stage='not_ready',proposals=0) for b in budgets}
    attempts=0;accepted=0;uphill=0;improvements=0;epoch_len=max(1,int(n*sweep_factor));last_time=elapsed();no_improve=0
    # Both variants have identical proposal-count-based cooling and 32-proposal checkpoints.
    # Init-only is logged separately; trained snapshots require a completed proposal block.
    initial_ms=last_time
    while elapsed()<budgets[-1]:
        epoch=attempts//epoch_len;T=T0*max(temperature_floor,alpha**epoch)
        m=min(32,epoch_len-attempts%epoch_len)
        rows=rng.integers(n,size=m);dests=rng.integers(k-1,size=m);u=rng.random(m)
        best,cur,a,up,imp=block(data,ind,ptr,lab,S,N,Q,xx,bestC,best,cur,rows,dests,u,T,csr,reference)
        attempts+=m;accepted+=a;uphill+=up;improvements+=imp
        if imp:no_improve=0
        no_improve+=m
        # charge copying the immutable checkpoint before timestamp
        C=bestC.copy();dt=elapsed()
        for b in budgets:
            if dt<=b: snapshots[b]=dict(ready=True,time_ms=dt,centers=C,stage='SA_REFERENCE' if reference else 'SA_DELTA',proposals=attempts,assigned_sse=best)
        if T<=T0*temperature_floor and no_improve>=10*epoch_len:break
    return snapshots,dict(init_sha256=h,initial_labels_sha256=label_hash,initial_ms=initial_ms,T0=T0,alpha=alpha,accept0=accept0,sweep_factor=sweep_factor,proposals=attempts,accepted=accepted,uphill=uphill,improvements=improvements,wall_ms=elapsed())
