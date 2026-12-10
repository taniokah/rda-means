import numpy as np
from numba import njit

def mse(X,C):
    Z=np.asarray(X,dtype=np.float64); C=np.asarray(C,dtype=np.float64)
    d2=np.einsum('ij,ij->i',Z,Z)[:,None]+np.einsum('ij,ij->i',C,C)[None,:]-2*(Z@C.T)
    return float(np.maximum(d2.min(axis=1),0).mean())


@njit(cache=True)
def sums_numba(X,L,k):
    n,d=X.shape;S=np.zeros((k,d),np.float64);N=np.zeros(k,np.int64)
    for i in range(n):
        j=L[i];N[j]+=1
        for h in range(d):S[j,h]+=X[i,h]
    return S,N


@njit(cache=True)
def sweep(X,XX,L,S,N,Q,order,cs):
    n,d=X.shape;nc=cs.shape[1];moved=0
    for t in range(len(order)):
        i=order[t];a=L[i];na=N[a]
        if na<=1:continue
        x2=XX[i];da=0.
        for h in range(d):da+=X[i,h]*S[a,h]
        remove=na/(na-1.)*(x2+Q[a]/(na*na)-2*da/na)
        best=-1;best_cost=remove-1e-12*(1.+abs(remove));bd=0.
        for r in range(nc):
            j=cs[i,r]
            if j==a:continue
            nj=N[j];dot=0.
            for h in range(d):dot+=X[i,h]*S[j,h]
            if nj>0:cost=nj/(nj+1.)*(x2+Q[j]/(nj*nj)-2*dot/nj)
            else:cost=0.
            if cost<best_cost:
                best=j;best_cost=cost;bd=dot
        if best<0:continue
        Q[a]+=x2-2*da;Q[best]+=x2+2*bd
        N[a]-=1;N[best]+=1
        for h in range(d):
            z=X[i,h];S[a,h]-=z;S[best,h]+=z
        L[i]=best;moved+=1
    return moved


def candidates(X,S,N,q):
    C=S/N[:,None]
    scores=np.sum(C*C,axis=1)[None,:]-2*(X@C.T)
    if q>=len(N):return np.ascontiguousarray(np.argsort(scores,axis=1),dtype=np.int32)
    return np.ascontiguousarray(np.argpartition(scores,q-1,axis=1)[:,:q],dtype=np.int32)


@njit(cache=True)
def sample_deltas(X,XX,L,S,N,Q,ids,cs,picks):
    d=X.shape[1];out=np.zeros(len(ids),np.float64)
    for t in range(len(ids)):
        i=ids[t];a=L[i];b=cs[i,picks[t]%cs.shape[1]]
        if a==b or N[a]<=1:continue
        x2=XX[i];na=N[a];nb=N[b];xa=0.;xb=0.
        for h in range(d):
            xa+=X[i,h]*S[a,h];xb+=X[i,h]*S[b,h]
        loss=na/(na-1.)*(x2+Q[a]/(na*na)-2.*xa/na)
        gain=nb/(nb+1.)*(x2+Q[b]/(nb*nb)-2.*xb/nb)
        out[t]=gain-loss
    return out


@njit(cache=True)
def metropolis(X,XX,L,S,N,Q,ids,cs,picks,uniforms,T):
    d=X.shape[1];moved=0;uphill=0
    for t in range(len(ids)):
        i=ids[t];a=L[i];b=cs[i,picks[t]%cs.shape[1]]
        if a==b or N[a]<=1:continue
        x2=XX[i];na=N[a];nb=N[b];xa=0.;xb=0.
        for h in range(d):
            xa+=X[i,h]*S[a,h];xb+=X[i,h]*S[b,h]
        loss=na/(na-1.)*(x2+Q[a]/(na*na)-2.*xa/na)
        gain=nb/(nb+1.)*(x2+Q[b]/(nb*nb)-2.*xb/nb)
        delta=gain-loss
        if delta>0.:
            p=np.exp(-min(700.,delta/max(T,1e-300)))
            if uniforms[t]>=p:continue
            uphill+=1
        Q[a]+=x2-2.*xa;Q[b]+=x2+2.*xb
        N[a]-=1;N[b]+=1
        for h in range(d):
            z=X[i,h];S[a,h]-=z;S[b,h]+=z
        L[i]=b;moved+=1
    return moved,uphill

