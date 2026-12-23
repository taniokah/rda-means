"""RDA-means v154: unified API for dense and native CSR.

Dense engine is the original v148 with random one-start adapter, unchanged.
CSR engine combines the old dynamically updated feature->centroid inverted index,
exact Hartigan SSE-delta relocation, and v148-style Metropolis/reheat/rollback.
The sparse annealing proposal implementation is new and *not* numerically identical
or equivalently tuned to the dense v148 kernel; one fixed global policy, no
per-dataset tuning. Fit time charges CSR canonicalization, random initialization,
index construction, proposals, snapshots and all in-fit scoring. JIT compilation
is prewarmed separately and excluded from steady-state benchmark timing.
"""
from __future__ import annotations
import time, math
from typing import Iterable
import numpy as np
from numba import njit
from scipy import sparse
from . import packed_postings
from .index_hartigan import indexed_hartigan_epoch
from .legacy_inverted import _initialize, _index_from_sums, _posting_delta

CHECKPOINTS = (5.,50.,500.,1000.,2000.,10000.,60000.)
HEATS = (1.,2.,4.,8.,12.,16.,24.,32.,16.,8.,24.,48.,12.,4.)
HIGH_HEATS = (8.,16.,24.,48.,64.,32.,16.,8.,4.,12.,32.,48.,24.,8.)

@njit(cache=True)
def indexed_metropolis_block(indptr,indices,data,order,proposals,uniforms,
                             labels,S,N,Q,xx,k,head,nex,prv,temperature,packed_tail=None):
    """Exact deltas. Random candidate proposals with Metropolis acceptance."""
    moves=0;uphill=0
    for t in range(len(order)):
        i=int(order[t]);a=int(labels[i]);b=int(proposals[t]);
        if b==a or N[a]<=1 or N[b]<=0:continue
        da=0.;db=0.
        for p in range(indptr[i],indptr[i+1]):
            h=indices[p];v=data[p]
            da+=v*S[h*k+a];db+=v*S[h*k+b]
        na=N[a];nb=N[b]
        rem=na/(na-1.)*max(0.,xx[i]+Q[a]/(na*na)-2.*da/na)
        add=nb/(nb+1.)*max(0.,xx[i]+Q[b]/(nb*nb)-2.*db/nb)
        delta=add-rem
        accept=delta < -1e-12
        if not accept and temperature>0. and delta>=0.:
            accept=uniforms[t]<np.exp(-delta/temperature)
            if accept:uphill+=1
        if accept:
            Q[a]+=xx[i]-2.*da
            Q[b]+=xx[i]+2.*db
            for p in range(indptr[i],indptr[i+1]):
                h=indices[p];v=data[p]
                if packed_tail is None:
                    _posting_delta(h,a,-v,k,S,head,nex,prv)
                    _posting_delta(h,b,+v,k,S,head,nex,prv)
                else:
                    # The first three arrays are offsets, ends and cluster IDs.
                    sums, pos = packed_tail
                    packed_postings.change(S,k,h,a,-v,head,nex,prv,sums,pos)
                    packed_postings.change(S,k,h,b, v,head,nex,prv,sums,pos)
            N[a]-=1;N[b]+=1;labels[i]=b;moves+=1
    return moves,uphill

@njit(cache=True)
def _sample_positive_deltas(indptr,indices,data,ids,bs,L,S,N,Q,xx,k):
    pos=np.empty(len(ids),np.float64);n=0
    for q in range(len(ids)):
        i=int(ids[q]);a=int(L[i]);b=int(bs[q])
        if a==b or N[a]<=1 or N[b]<=0:continue
        da=0.;db=0.
        for p in range(indptr[i],indptr[i+1]):
            h=indices[p];v=data[p]
            da+=v*S[h*k+a];db+=v*S[h*k+b]
        na=N[a];nb=N[b]
        rem=na/(na-1.)*max(0.,xx[i]+Q[a]/(na*na)-2.*da/na)
        add=nb/(nb+1.)*max(0.,xx[i]+Q[b]/(nb*nb)-2.*db/nb)
        delta=add-rem
        if delta>1.e-10:pos[n]=delta;n+=1
    return pos[:n]


def _random_partition(n,k,seed):
    rng=np.random.default_rng(int(seed)+7919)
    L=rng.integers(k,size=n,dtype=np.int32)
    ct=np.bincount(L,minlength=k)
    for j in np.flatnonzero(ct==0):
        a=int(np.argmax(ct));i=int(np.flatnonzero(L==a)[-1])
        L[i]=j;ct[a]-=1;ct[j]+=1
    return np.ascontiguousarray(L,np.int32)


def sparse_fit_path(X,k,seed,budgets=CHECKPOINTS,*,start_kind="partition",greedy_epochs=3,
                    block=256,proposal_fraction=.55,anneal=True,
                    max_reheats=1000,csr_index='linked',index_report=None):
    """Snapshot centers of the best assigned-Train-SSE state by each deadline.

    No external oracle, validation or test data is used in selection. A computation
    finishing after the deadline cannot be reported as finished before it.
    """
    tick=time.perf_counter()
    budgets=tuple(sorted(set(map(float,budgets))))
    if not budgets or budgets[0]<=0:raise ValueError('Invalid budgets')
    if not sparse.isspmatrix_csr(X):raise TypeError('CSR required')
    # All method-specific layout conversions and posting construction are timed.
    X=X.astype(np.float64,copy=True)
    X.sum_duplicates();X.sort_indices()
    X.indptr=np.ascontiguousarray(X.indptr);X.indices=np.ascontiguousarray(X.indices,dtype=np.int32)
    if not np.isfinite(X.data).all():raise ValueError('nonfinite sparse data')
    n,d=X.shape
    if int(d)*int(k) > np.iinfo(np.int32).max:
        raise ValueError('CSR index exceeds int32 address range')
    layout, why = packed_postings.select_index(csr_index, k, X.data)
    if index_report is not None:
        index_report.update(selected_csr_index=layout, csr_index_reason=why)
    # Resolve once per invocation, including any active legacy parallel patch.
    if layout == 'packed':
        sweep = packed_postings.packed_clear
        def build_index(sums):
            return packed_postings.build(sums, k, d, X.indices)
    else:
        sweep = indexed_hartigan_epoch
        def build_index(sums):
            return _index_from_sums(sums, k, d)
    # Memory/throughput adaptation only, independent of dataset identity.
    # Avoid copying million-element labels and large indexed sum tables after
    # every tiny improvement when N or D*K is very large.
    large_state=(n>=100000 or d*k>=1000000)
    save_throttle_ms=(250. if d*k>=1000000 else 50.) if large_state else 0.
    if n>=100000:block=max(block,2048)
    if not 1<k<=n:raise ValueError('invalid k')
    elapsed=lambda:1000.*(time.perf_counter()-tick)
    ans={}
    checkpoint_idx=0
    best_centers=None;best_time=float('nan');best_loss=float('inf');best_stage='N/A'
    # Independent immutable checkpoint ledger. Once a valid state exists at a
    # deadline, later updates must NEVER invalidate that earlier snapshot.
    ledger={}
    def mark_best():
        if best_centers is None:return
        for deadline in budgets:
            if best_time <= deadline:
                ledger[deadline]=(best_time,best_centers,best_stage,best_loss)
    def save_completed():
        nonlocal checkpoint_idx
        moment=elapsed()
        # At deadline crossing, use the PREVIOUS complete model, never one
        # computed after the crossed deadline.
        while checkpoint_idx<len(budgets) and budgets[checkpoint_idx]<moment:
            b=budgets[checkpoint_idx]
            ans[b]=dict(ready=best_centers is not None and best_time<=b,
                time_ms=best_time if best_centers is not None and best_time<=b else float('nan'),
                centers=best_centers.copy() if best_centers is not None and best_time<=b else None,
                stage=best_stage if best_centers is not None and best_time<=b else 'N/A',
                assigned_sse=best_loss if best_centers is not None and best_time<=b else float('nan'))
            checkpoint_idx+=1
        return moment
    # A cache of best STATE for rollbacks; all copied at fully completed blocks.
    if start_kind == 'partition':
        lab=_random_partition(n,k,seed)
    elif start_kind in ('random_points','kmeans++'):
        if start_kind=='random_points':
            rng0=np.random.default_rng(int(seed)*1129+43)
            C0=X[rng0.choice(n,k,replace=False)].toarray()
        else:
            from sklearn.cluster import kmeans_plusplus
            C0,_=kmeans_plusplus(X,n_clusters=k,random_state=int(seed),n_local_trials=None)
        # Audit-consistent precision: all algorithms receive the same float32-centers.
        C0=np.ascontiguousarray(C0,dtype=np.float32).astype(np.float64)
        from .rda_sparse import _nearest
        lab=_nearest(X,C0)
        # Repair any empty cluster deterministically (the new centroid may be
        # initially unused, but assigned SSE requires strictly positive N).
        ct=np.bincount(lab,minlength=k)
        for b in np.flatnonzero(ct==0):
            a=int(np.argmax(ct))
            i=int(np.flatnonzero(lab==a)[-1])
            lab[i]=b;ct[a]-=1;ct[b]+=1
        lab=np.ascontiguousarray(lab,dtype=np.int32)
    else:
        raise ValueError(start_kind)
    S,N,Q,_,xx=_initialize(X.indptr,X.indices,X.data,lab,k,d)
    postings=build_index(S)
    curr=float(xx.sum()-np.sum(Q/N))
    moment=save_completed()
    if moment<=budgets[-1]:
        best_loss=curr;best_centers=S.reshape(d,k).T/N[:,None]
        best_centers=best_centers.copy();best_time=elapsed();best_stage='indexed_initial'
        best_state=(lab.copy(),S.copy(),N.copy(),Q.copy())
        mark_best()
    else:
        for b in budgets:
            ans[b]=dict(ready=False,time_ms=np.nan,centers=None,stage='N/A',assigned_sse=np.nan)
        return ans,dict(indexed_build_ms=moment,greedy_moves=0,reheats=0)
    rng=np.random.default_rng(int(seed)*1000+1)
    greedy_moves=0
    for epoch in range(greedy_epochs):
        if elapsed()>=budgets[-1]:break
        order=np.ascontiguousarray(rng.permutation(n),np.int32)
        moved_epoch=0
        for lo in range(0,n,block):
            if elapsed()>=budgets[-1]:break
            moved=sweep(X.indptr,X.indices,X.data,order[lo:lo+block],
                       lab,S,N,Q,xx,k,*postings)
            moved_epoch+=int(moved)
            moment=save_completed()
            loss=float(xx.sum()-np.sum(Q/N))
            if loss<best_loss-1e-9 and moment<=budgets[-1] and (not large_state or moment-best_time>=save_throttle_ms):
                best_loss=loss;best_centers=(S.reshape(d,k).T/N[:,None]).copy()
                best_time=elapsed();best_stage='indexed_greedy'
                best_state=(lab.copy(),S.copy(),N.copy(),Q.copy())
                mark_best()
        greedy_moves+=moved_epoch
        # Preserve all completed greedy improvements before the first reheat;
        # otherwise a throttled large-state path could restore stale labels.
        moment=save_completed()
        loss=float(xx.sum()-np.sum(Q/N))
        if loss<best_loss-1e-9 and moment<=budgets[-1]:
            best_loss=loss;best_centers=(S.reshape(d,k).T/N[:,None]).copy()
            best_time=elapsed();best_stage='indexed_greedy_epoch'
            best_state=(lab.copy(),S.copy(),N.copy(),Q.copy())
            mark_best()
        if moved_epoch==0:break
    reheat_count=0
    if anneal and elapsed()<budgets[-1]:
        rr=np.random.default_rng(int(seed)*193+9193)
        m=min(256,n)
        ids=np.ascontiguousarray(rr.choice(n,m,replace=False),np.int32)
        bs=np.ascontiguousarray(rr.integers(k,size=m),np.int32)
        ds=_sample_positive_deltas(X.indptr,X.indices,X.data,ids,bs,lab,S,N,Q,xx,k)
        temperature=(float(np.median(ds)) if len(ds) else max(best_loss/n*.01,1e-10))/(-math.log(.30))
        temp0=max(temperature,1e-10)
        for ep in range(max_reheats):
            if elapsed()>=budgets[-1]:break
            reheat_count+=1
            # Restore best TRAIN assigned-SSE state, then reheat + exact quench.
            lab[:],S[:],N[:],Q[:]=(a.copy() for a in best_state)
            del postings
            postings=build_index(S)
            temp=temp0*(HEATS[ep] if ep<len(HEATS) else HIGH_HEATS[(ep-len(HEATS))%len(HIGH_HEATS)])
            cnt=min(n,max(1,int(round(proposal_fraction*n))))
            inds=np.ascontiguousarray(rr.choice(n,cnt,replace=False),np.int32)
            proposals=np.ascontiguousarray(rr.integers(k,size=cnt),np.int32)
            unifs=np.ascontiguousarray(rr.random(cnt),np.float64)
            for lo in range(0,cnt,block):
                if elapsed()>=budgets[-1]:break
                indexed_metropolis_block(X.indptr,X.indices,X.data,inds[lo:lo+block],
                    proposals[lo:lo+block],unifs[lo:lo+block],lab,S,N,Q,xx,k,
                    *postings[:3],temp,postings[3:] if layout == "packed" else None)
                save_completed()
            if elapsed()>=budgets[-1]:break
            order=np.ascontiguousarray(rr.permutation(n),np.int32)
            for lo in range(0,n,block):
                if elapsed()>=budgets[-1]:break
                sweep(X.indptr,X.indices,X.data,order[lo:lo+block],
                    lab,S,N,Q,xx,k,*postings)
                moment=save_completed()
                loss=float(xx.sum()-np.sum(Q/N))
                if loss<best_loss-1e-9 and moment<=budgets[-1] and (not large_state or moment-best_time>=save_throttle_ms):
                    best_loss=loss;best_centers=(S.reshape(d,k).T/N[:,None]).copy()
                    best_time=elapsed();best_stage='indexed_reheat_quench'
                    best_state=(lab.copy(),S.copy(),N.copy(),Q.copy())
                    mark_best()
            # Quench end: commit any smaller but complete improvement before
            # starting another perturbation, including large-state fits.
            moment=save_completed()
            loss=float(xx.sum()-np.sum(Q/N))
            if loss<best_loss-1e-9 and moment<=budgets[-1]:
                best_loss=loss;best_centers=(S.reshape(d,k).T/N[:,None]).copy()
                best_time=elapsed();best_stage='indexed_reheat_quench_end'
                best_state=(lab.copy(),S.copy(),N.copy(),Q.copy())
                mark_best()
    # Fill all deadlines with the most recently completed best-Train state.
    save_completed()
    while checkpoint_idx<len(budgets):
        b=budgets[checkpoint_idx]
        ok=best_centers is not None and best_time<=b
        ans[b]=dict(ready=bool(ok),time_ms=best_time if ok else np.nan,
                    centers=best_centers.copy() if ok else None,
                    stage=best_stage if ok else 'N/A',assigned_sse=best_loss if ok else np.nan)
        checkpoint_idx+=1
    for deadline in budgets:
        if deadline in ledger:
            tm,cen,st,ls=ledger[deadline]
            ans[deadline]=dict(ready=True,time_ms=tm,centers=cen.copy(),stage=st,assigned_sse=ls)
        else:
            ans[deadline]=dict(ready=False,time_ms=np.nan,centers=None,stage='N/A',assigned_sse=np.nan)
    return ans,dict(indexed_build_ms=moment,greedy_moves=greedy_moves,reheats=reheat_count)


def fit_path(X,k,seed,budgets=CHECKPOINTS):
    """The *single* model API. Execution kernel chosen solely by storage format."""
    if sparse.issparse(X):
        if not sparse.isspmatrix_csr(X):
            # Convert inside fit timing? sparse_fit_path starts the timer after this
            # call; callers should pass CSR as benchmark contract requires.
            raise TypeError('Use native CSR for sparse inputs')
        return sparse_fit_path(X,k,seed,budgets)[0]
    from .cbi_random_init_v150 import make_initials,run_cbi
    X=np.ascontiguousarray(X)
    cc,ss,init_ms=make_initials(X,k,seed,1)
    return run_cbi(X,cc,ss,init_ms,budgets=budgets,mode='one')


def warmup():
    """Compile both sparse kernels outside fit timing; environment setup only."""
    rng=np.random.default_rng(31)
    X=sparse.random(180,48,density=.10,format='csr',random_state=31)
    X.data=rng.normal(size=X.nnz)
    X.sum_duplicates();X.sort_indices()
    sparse_fit_path(X,8,31,budgets=(25.,),greedy_epochs=1,block=24,anneal=True,max_reheats=2)


def validate_exact_sparse():
    """Test signed sparse vectors, posting links, and true assigned SSE after moves."""
    rng=np.random.default_rng(347)
    X=sparse.random(250,64,density=.07,format='csr',random_state=34)
    X.data=rng.normal(size=X.nnz)
    X.sort_indices();X.sum_duplicates()
    k=8;n,d=X.shape
    L=_random_partition(n,k,347)
    S,N,Q,_,xx=_initialize(X.indptr,X.indices,X.data,L,k,d)
    h,nx,pv=_index_from_sums(S,k,d)
    before=float(xx.sum()-np.sum(Q/N))
    order=np.arange(n,dtype=np.int32)
    moved=indexed_hartigan_epoch(X.indptr,X.indices,X.data,order,L,S,N,Q,xx,k,h,nx,pv)
    assigned_direct=float(np.sum(np.square(X.toarray()-S.reshape(d,k).T[L]/N[L,None])))
    assigned_cached=float(xx.sum()-np.sum(Q/N))
    if not np.isclose(assigned_direct,assigned_cached,rtol=1e-9,atol=1e-8):
        raise AssertionError(('delta error',assigned_direct,assigned_cached))
    if assigned_cached>before+1e-8:raise AssertionError(('greedy worsened',before,assigned_cached))
    props=np.ascontiguousarray(rng.integers(k,size=n),np.int32)
    uniforms=np.ascontiguousarray(rng.random(n),np.float64)
    nmov,nup=indexed_metropolis_block(X.indptr,X.indices,X.data,order,props,uniforms,
        L,S,N,Q,xx,k,h,nx,pv,temperature=.25)
    assigned_direct2=float(np.sum(np.square(X.toarray()-S.reshape(d,k).T[L]/N[L,None])))
    assigned_cached2=float(xx.sum()-np.sum(Q/N))
    if not np.isclose(assigned_direct2,assigned_cached2,rtol=1e-9,atol=1e-8):
        raise AssertionError(('metropolis error',assigned_direct2,assigned_cached2))
    # Posting lists must reflect S exactly after dynamic insertions/deletions.
    hh,nn,pp=_index_from_sums(S,k,d)
    for feat in range(d):
        active=set();node=h[feat]
        while node>=0:
            if node in active:raise AssertionError('Posting cycle')
            active.add(node);node=nx[node]
        expected=set(feat*k+int(j) for j in np.flatnonzero(S[feat*k:feat*k+k]!=0))
        if active!=expected:raise AssertionError(('posting mismatch',feat,active,expected))
    return dict(before=before,after_greedy=assigned_cached,after_metropolis=assigned_cached2,
                greedy_moves=int(moved),metropolis_moves=int(nmov),uphill_moves=int(nup))

if __name__=='__main__':
    print('exact delta',validate_exact_sparse())
    warmup()
