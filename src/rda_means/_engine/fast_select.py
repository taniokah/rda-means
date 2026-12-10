import numpy as np
from numba import njit
@njit(cache=True)
def topk_rows(scores,q):
    n,k=scores.shape
    out=np.empty((n,q),np.int32)
    for i in range(n):
        best=np.empty(q,np.float32)
        for t in range(q):best[t]=np.inf;out[i,t]=-1
        for j in range(k):
            x=scores[i,j]
            if x>=best[q-1]:continue
            at=q-1
            while at>0 and x<best[at-1]:
                best[at]=best[at-1];out[i,at]=out[i,at-1];at-=1
            best[at]=x;out[i,at]=j
    return out
@njit(cache=True)
def top2_rows(scores):
    n,k=scores.shape;out=np.empty((n,2),np.int32)
    for i in range(n):
        v1=np.inf;v2=np.inf;j1=-1;j2=-1
        for j in range(k):
            v=scores[i,j]
            if v<v1:
                v2=v1;j2=j1;v1=v;j1=j
            elif v<v2:
                v2=v;j2=j
        out[i,0]=j1;out[i,1]=j2
    return out
