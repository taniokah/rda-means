"""Independent implementation of Clement & Steinerberger, arXiv 2604.21798, Algorithm 1. All K-1 destinations."""
import numpy as np
from scipy import sparse
from numba import njit
from rda_means._engine.rda_sparse import _nearest
from rda_means._engine.cbi_random_init_v150 import prep_one
from rda_means._engine.legacy_inverted import _initialize

def prepare(x,c):
    k=len(c)
    if sparse.issparse(x):
        z=x.astype(np.float64,copy=True);z.sum_duplicates();z.sort_indices()
        y=_nearest(z,c)
        h=np.bincount(y,minlength=k)
        for b in np.flatnonzero(h==0):
            a=int(h.argmax());j=np.flatnonzero(y==a)[-1];y[j]=b;h[a]-=1;h[b]+=1
        s,h,q,_,xx=_initialize(z.indptr,z.indices,z.data,y,k,x.shape[1])
        return (y,s.reshape(-1,k),h,q,xx,z.data,z.indptr,z.indices,True)
    (z,_,xx,y,s,h,q,_),_,_=prep_one(x,[c],[1],'random_single')
    return y,s.T.copy(),h,q,xx,z.ravel(),np.empty(0,np.int32),np.empty(0,np.int32),False

@njit(cache=True)
def sweep(y,s,h,q,xx,v,p,idx,csr,order,ratio):
    d,k=s.shape
    inv=1./h
    dots=np.zeros(k)
    moved=up=0
    for i in order:
        a=y[i]
        if h[a]<=1:continue
        dots[:]=0.
        lo=p[i] if csr else i*d
        hi=p[i+1] if csr else lo+d
        for r in range(lo,hi):
            l=idx[r] if csr else r-lo
            w=v[r]
            for j in range(k):dots[j]+=w*s[l,j]
        save=max(0.,xx[i]+(q[a]*inv[a]-2*dots[a])*inv[a])*(h[a]/(h[a]-1.))
        cost=np.inf;b=-1
        for j in range(k):
            if j==a:continue
            ins=max(0.,xx[i]+(q[j]*inv[j]-2*dots[j])*inv[j])*(h[j]/(h[j]+1.))
            if ins<cost:cost=ins;b=j
        if cost<=ratio*save:
            moved+=1;up+=int(cost>save)
            q[a]+=xx[i]-2*dots[a];q[b]+=xx[i]+2*dots[b]
            for r in range(lo,hi):
                l=idx[r] if csr else r-lo
                s[l,a]-=v[r];s[l,b]+=v[r]
            h[a]-=1;h[b]+=1
            inv[a]=1./h[a];inv[b]=1./h[b]
            y[i]=b
    return moved,up

def run(base,seed,cap,rep=0,trace=None):
    args=tuple(a.copy() for a in base[:4])+base[4:]
    y,s,h=args[:3]
    rng=np.random.default_rng([seed,32017,rep])
    m=u=0
    for t in range(cap):
        order=rng.permutation(len(y))
        changes,up=sweep(*args,order,1.5-.5*t/cap)
        m+=changes;u+=up
        if trace is not None:trace.append((order,y.copy(),s.copy(),h.copy(),changes,up))
        if changes==0:break
    return (s.T/h[:,None]).copy(order='C'),t+1,m,u
