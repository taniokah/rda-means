"""v132 exploratory early trajectory: reuse v131 exact SSE-delta kernel;
compare deterministic data-derived point orders and shortlist sizes.
No Lloyd inside CBI. Float32 only for initial assignment/candidate ranking,
full-dimensional float64 state and SSE-delta.
"""
from __future__ import annotations
import time
import numpy as np
from numba import njit
from fast_select import top2_rows
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent / 'CBI_v131_shorttime'))
import cbi_v115_candidates as cb
from cbi_v123_kernels import dense_first

@njit(cache=True)
def fused_stats(X,L,k):
    n,d=X.shape
    S=np.zeros((k,d),np.float64);N=np.zeros(k,np.int64);XX=np.zeros(n,np.float64)
    for i in range(n):
        j=L[i];N[j]+=1
        for h in range(d):
            z=X[i,h];S[j,h]+=z;XX[i]+=z*z
    return S,N,XX

def fit(X0,C00,seed,order_policy='norm',q=4,first_kernel='B',sweeps=2,
        score_precision='float32',reuse_first=False,freeze_candidates=False,return_info=False,
        partial_refresh=0.,partial_policy='moved',
        second_fraction=1.,second_policy='moved',select='partition',
        inplace_scores=False, single_destination=False,return_state=False):
    t0=time.perf_counter()
    X=np.ascontiguousarray(X0,np.float64)
    C0=np.ascontiguousarray(C00,np.float64)
    n,d=X.shape;k=len(C0)
    X32=np.ascontiguousarray(X0,np.float32)
    C032=np.ascontiguousarray(C00,np.float32)
    if inplace_scores:
        initial=X32@C032.T
        initial *= -2
        initial += np.einsum('ij,ij->i',C032,C032)[None,:]
    else:
        initial=np.einsum('ij,ij->i',C032,C032)[None,:]-2*(X32@C032.T)
    L=np.ascontiguousarray(initial.argmin(axis=1),np.int32)
    S,N,XX=fused_stats(X,L,k)
    if np.any(N==0):
        for a in np.flatnonzero(N==0):
            owner=int(np.argmax(N));j=int(np.flatnonzero(L==owner)[-1]);L[j]=a
        S,N,XX=fused_stats(X,L,k)
    Q=np.einsum('ij,ij->i',S,S)
    p=np.random.default_rng(int(seed)).permutation(n)
    order=np.ascontiguousarray(p[np.argsort(-XX[p],kind='stable')],np.int32)
    if select not in ('partition','top2','min2'):raise ValueError(select)
    stage=[]
    for ep in range(sweeps):
        if ep==1 and partial_refresh>0:
            take=max(1,int(round(n*partial_refresh)))
            if partial_policy=='moved':
                ix=np.flatnonzero(L!=Lprev)
                if len(ix)<take:
                    remain=np.flatnonzero(L==Lprev)
                    remain=remain[np.argsort(-XX[remain],kind='stable')]
                    ix=np.concatenate((ix,remain[:take-len(ix)]))
                elif len(ix)>take: ix=ix[np.argsort(-XX[ix],kind='stable')[:take]]
            elif partial_policy=='norm':ix=np.argsort(-XX,kind='stable')[:take]
            elif partial_policy=='margin':ix=np.argsort(last_margin,kind='stable')[:take]
            else:raise ValueError(partial_policy)
            means=np.ascontiguousarray(S/N[:,None],np.float32)
            sc_part=np.einsum('ij,ij->i',means,means)[None,:]-2*(np.ascontiguousarray(X32[ix])@means.T)
            qq=min(q,k)
            new_ids=np.argpartition(sc_part,qq-1,axis=1)[:,:qq] if qq<k else np.argsort(sc_part,axis=1)
            ids[ix]=new_ids.astype(np.int32)
        elif ep==0 or not (reuse_first or freeze_candidates):
            if ep==0 and reuse_first:
                sc=initial
            else:
                cc=np.ascontiguousarray(S/N[:,None],np.float32)
                if inplace_scores:
                    sc=X32@cc.T
                    sc *= -2
                    sc += np.einsum('ij,ij->i',cc,cc)[None,:]
                else:
                    sc=np.einsum('ij,ij->i',cc,cc)[None,:]-2*(X32@cc.T)
            qq=min(q,k)
            if qq==2 and select=='top2':
                ids=top2_rows(sc)
            elif qq==2 and select=='min2':
                j1=np.argmin(sc,axis=1)
                sc[np.arange(n),j1]=np.inf
                j2=np.argmin(sc,axis=1)
                ids=np.ascontiguousarray(np.column_stack((j1,j2)),np.int32)
            else:
                ids=np.ascontiguousarray(np.argpartition(sc,qq-1,axis=1)[:,:qq],np.int32) if qq<k else np.ascontiguousarray(np.argsort(sc,axis=1),np.int32)
        if ep==0:
            Lprev=L.copy()
            near=np.partition(sc,1,axis=1)[:,:2]
            last_margin=near[:,1]-near[:,0]
            if order_policy=='norm':score=-XX
            elif order_policy=='margin':
                near=np.partition(sc,1,axis=1)[:,:2]
                score=near[:,1]-near[:,0]
            elif order_policy in ('gain','loss','assign_error'):
                Csq=np.einsum('ij,ij->i',np.asarray(S/N[:,None],np.float64),np.asarray(S/N[:,None],np.float64))
                # recalc full-dist owner estimate from current state scores
                own=XX+sc[np.arange(n),L]
                rem=np.where(N[L]>1,N[L]/np.maximum(1,N[L]-1)*np.maximum(own,0),0)
                if order_policy=='loss' or order_policy=='assign_error':score=-rem
                else:
                    ds=XX[:,None]+np.take_along_axis(sc,ids,axis=1)
                    dst=N[ids]/(N[ids]+1)*np.maximum(ds,0)
                    dst[ids==L[:,None]]=np.inf
                    g=rem-np.min(dst,axis=1)
                    score=-g
            elif order_policy=='random':score=np.zeros(n)
            else:raise ValueError(order_policy)
            order=np.ascontiguousarray(p[np.argsort(score[p],kind='stable')],np.int32) if order_policy!='random' else np.ascontiguousarray(p,np.int32)
        current_order=order
        if ep==1 and second_fraction<1.:
            count=max(1,int(round(n*second_fraction)))
            if second_policy=='norm':chosen=order[:count]
            elif second_policy=='margin':chosen=np.argsort(last_margin,kind='stable')[:count]
            elif second_policy=='moved':
                ix=np.flatnonzero(L!=Lprev)
                if len(ix)<count:
                    remain=np.flatnonzero(L==Lprev)
                    remain=remain[np.argsort(-XX[remain],kind='stable')]
                    ix=np.concatenate((ix,remain[:count-len(ix)]))
                elif len(ix)>count:ix=ix[np.argsort(-XX[ix],kind='stable')[:count]]
                chosen=ix
            else:raise ValueError(second_policy)
            current_order=np.ascontiguousarray(chosen,np.int32)
        if single_destination and q==2:
            one=np.where(ids[:,0]==L,ids[:,1],ids[:,0]).astype(np.int32)[:,None]
            current_ids=np.ascontiguousarray(one,np.int32)
        else:current_ids=ids
        m=int(dense_first(X,XX,L,S,N,Q,current_order,current_ids) if first_kernel=='F' and ep==0 else cb.sweep(X,XX,L,S,N,Q,current_order,current_ids))
        stage.append({'epoch':ep+1,'time_ms':(time.perf_counter()-t0)*1000,'moved':m,'centers':(S/N[:,None]).copy()})
        if reuse_first and ep==0:
            # fresh state candidates for next stage
            pass
    info=dict(time_ms=(time.perf_counter()-t0)*1000,stage=stage)
    if return_state:
        info['state']=(X,X32,XX,L,S,N,Q,order)
        info['online_sse']=float(XX.sum()-np.sum(Q/N))
    return ((S/N[:,None]).copy(),info) if return_info else (S/N[:,None]).copy()
