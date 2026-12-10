"""CBI v123 experimental optimized strict single-point SSE-delta updates.

Maintain SSE statistics (labels, sum, count, squared norm); no Lloyd reassignments.
Never use approximate distances to accept a move. Different candidate backends
are kept outside these kernels.
"""
from __future__ import annotations
import math
import numpy as np
from numba import njit

@njit(cache=True)
def dense_first(X, XX, L, S, N, Q, order, cs):
    d=X.shape[1]; moved=0
    for z in range(len(order)):
        i=order[z]; a=L[i]; na=N[a]
        if na<=1: continue
        x2=XX[i]; da=0.
        for h in range(d): da+=X[i,h]*S[a,h]
        loss=na/(na-1.)*(x2+Q[a]/(na*na)-2.*da/na)
        target=-1; db=0.
        for p in range(cs.shape[1]):
            b=cs[i,p]
            if b==a:continue
            nb=N[b]; dot=0.
            for h in range(d):dot+=X[i,h]*S[b,h]
            add=nb/(nb+1.)*(x2+Q[b]/(nb*nb)-2.*dot/nb)
            if add<loss-1e-12*(1.+abs(loss)):
                target=b; db=dot;break
        if target<0:continue
        Q[a]+=x2-2.*da;Q[target]+=x2+2.*db
        N[a]-=1;N[target]+=1
        for h in range(d):
            v=X[i,h];S[a,h]-=v;S[target,h]+=v
        L[i]=target;moved+=1
    return moved

@njit(cache=True)
def dense_metropolis(X, XX, L, S, N, Q, ids, cs, picks, uniforms, T):
    d=X.shape[1];moved=0;uphill=0
    for t in range(len(ids)):
        i=ids[t];a=L[i];b=cs[i,picks[t]%cs.shape[1]]
        if a==b or N[a]<=1:continue
        x2=XX[i];na=N[a];nb=N[b];xa=0.;xb=0.
        for h in range(d):
            xa+=X[i,h]*S[a,h];xb+=X[i,h]*S[b,h]
        loss=na/(na-1.)*(x2+Q[a]/(na*na)-2.*xa/na)
        add=nb/(nb+1.)*(x2+Q[b]/(nb*nb)-2.*xb/nb)
        delta=add-loss
        if delta>0.:
            if uniforms[t]>=math.exp(-min(700.,delta/max(T,1e-300))):continue
            uphill+=1
        Q[a]+=x2-2.*xa;Q[b]+=x2+2.*xb
        N[a]-=1;N[b]+=1
        for h in range(d):
            v=X[i,h];S[a,h]-=v;S[b,h]+=v
        L[i]=b;moved+=1
    return moved,uphill

@njit(cache=True)
def dual_first(X, XX, L, S, N, Q, ST, order, cs):
    """As dense_first but keep ST for the v122 Approximate8 scorer."""
    d=X.shape[1];moved=0
    for z in range(len(order)):
        i=order[z];a=L[i];na=N[a]
        if na<=1:continue
        x2=XX[i];da=0.
        for h in range(d):da+=X[i,h]*S[a,h]
        loss=na/(na-1.)*(x2+Q[a]/(na*na)-2.*da/na)
        target=-1;db=0.
        for p in range(cs.shape[1]):
            b=cs[i,p]
            if b==a:continue
            nb=N[b];dot=0.
            for h in range(d):dot+=X[i,h]*S[b,h]
            add=nb/(nb+1.)*(x2+Q[b]/(nb*nb)-2.*dot/nb)
            if add<loss-1e-12*(1.+abs(loss)):
                target=b;db=dot;break
        if target<0:continue
        Q[a]+=x2-2.*da;Q[target]+=x2+2.*db
        N[a]-=1;N[target]+=1
        for h in range(d):
            v=X[i,h];S[a,h]-=v;S[target,h]+=v
            ST[h,a]-=v;ST[h,target]+=v
        L[i]=target;moved+=1
    return moved

@njit(cache=True)
def dual_metropolis(X,XX,L,S,N,Q,ST,ids,cs,picks,uniforms,T):
    d=X.shape[1];moved=0;uphill=0
    for t in range(len(ids)):
        i=ids[t];a=L[i];b=cs[i,picks[t]%cs.shape[1]]
        if a==b or N[a]<=1:continue
        x2=XX[i];na=N[a];nb=N[b];xa=0.;xb=0.
        for h in range(d):xa+=X[i,h]*S[a,h];xb+=X[i,h]*S[b,h]
        loss=na/(na-1.)*(x2+Q[a]/(na*na)-2.*xa/na)
        add=nb/(nb+1.)*(x2+Q[b]/(nb*nb)-2.*xb/nb)
        delta=add-loss
        if delta>0.:
            if uniforms[t]>=math.exp(-min(700.,delta/max(T,1e-300))):continue
            uphill+=1
        Q[a]+=x2-2.*xa;Q[b]+=x2+2.*xb
        N[a]-=1;N[b]+=1
        for h in range(d):
            v=X[i,h];S[a,h]-=v;S[b,h]+=v
            ST[h,a]-=v;ST[h,b]+=v
        L[i]=b;moved+=1
    return moved,uphill

@njit(cache=True)
def sparse_first(indptr, indices, vals, XX, L, S, N, Q, order, cs):
    """Exact Hartigan FIRST improvement, dot+update only over CSR nonzeros.
    S/Q stay dense sufficient statistics; sparse candidate retrieval is unchanged.
    """
    moved=0
    for z in range(len(order)):
        i=order[z];a=L[i];na=N[a]
        if na<=1:continue
        x2=XX[i];da=0.
        for t in range(indptr[i],indptr[i+1]):
            h=indices[t];da+=vals[t]*S[a,h]
        loss=na/(na-1.)*(x2+Q[a]/(na*na)-2.*da/na)
        target=-1;db=0.
        for p in range(cs.shape[1]):
            b=cs[i,p]
            if b==a:continue
            nb=N[b];dot=0.
            for t in range(indptr[i],indptr[i+1]):
                h=indices[t];dot+=vals[t]*S[b,h]
            add=nb/(nb+1.)*(x2+Q[b]/(nb*nb)-2.*dot/nb)
            if add<loss-1e-12*(1.+abs(loss)):
                target=b;db=dot;break
        if target<0:continue
        Q[a]+=x2-2.*da;Q[target]+=x2+2.*db
        N[a]-=1;N[target]+=1
        for t in range(indptr[i],indptr[i+1]):
            h=indices[t];v=vals[t];S[a,h]-=v;S[target,h]+=v
        L[i]=target;moved+=1
    return moved

@njit(cache=True)
def sparse_metropolis(indptr,indices,vals,XX,L,S,N,Q,ids,cs,picks,uniforms,T):
    moved=0;uphill=0
    for t in range(len(ids)):
        i=ids[t];a=L[i];b=cs[i,picks[t]%cs.shape[1]]
        if a==b or N[a]<=1:continue
        x2=XX[i];na=N[a];nb=N[b];xa=0.;xb=0.
        for t2 in range(indptr[i],indptr[i+1]):
            h=indices[t2];v=vals[t2];xa+=v*S[a,h];xb+=v*S[b,h]
        loss=na/(na-1.)*(x2+Q[a]/(na*na)-2.*xa/na)
        add=nb/(nb+1.)*(x2+Q[b]/(nb*nb)-2.*xb/nb)
        delta=add-loss
        if delta>0.:
            if uniforms[t]>=math.exp(-min(700.,delta/max(T,1e-300))):continue
            uphill+=1
        Q[a]+=x2-2.*xa;Q[b]+=x2+2.*xb
        N[a]-=1;N[b]+=1
        for t2 in range(indptr[i],indptr[i+1]):
            h=indices[t2];v=vals[t2];S[a,h]-=v;S[b,h]+=v
        L[i]=b;moved+=1
    return moved,uphill
