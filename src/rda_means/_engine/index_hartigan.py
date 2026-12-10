"""Exploratory exact-SSE-delta indexed Hartigan relocation for native CSR.
Same objective for positive and signed CSR, dynamically maintained centroid postings.
Reuses the historical v9J posting-list representation; not the v148 annealing implementation.
"""
import numpy as np
from numba import njit

@njit(cache=True)
def indexed_hartigan_epoch(indptr, indices, data, order, labels,
                           S, counts, Q, xx, k, head, nex, prv):
    moved=0; visited=np.zeros(k,np.int64); dots=np.zeros(k,np.float64)
    touched=np.empty(k,np.int32); stamp=np.int64(0)
    for tt in range(len(order)):
        i=order[tt];a=labels[i]
        if counts[a]<=1:continue
        stamp+=1; ntouched=0
        for p in range(indptr[i],indptr[i+1]):
            h=indices[p];v=data[p];node=head[h]
            while node>=0:
                j=node-h*k
                if visited[j]!=stamp:
                    visited[j]=stamp; touched[ntouched]=j;ntouched+=1;dots[j]=0.
                dots[j]+=v*S[node]
                node=nex[node]
        n_a=counts[a]
        da=dots[a] if visited[a]==stamp else 0.
        # Exact SSE removal reduction, with rounding safeguard on distances.
        rem=n_a/(n_a-1.)*max(0.,xx[i]+Q[a]/(n_a*n_a)-2.*da/n_a)
        best=0.;best_j=-1;best_dot=0.
        # Evaluate every cluster's no-overlap cost: base plus dot corrections.
        # No assumption of nonnegative coordinates is necessary.
        for b in range(k):
            if b==a or counts[b]==0:continue
            nb=counts[b]
            dot=dots[b] if visited[b]==stamp else 0.
            new_cost=nb/(nb+1.)*max(0.,xx[i]+Q[b]/(nb*nb)-2.*dot/nb)
            delta=new_cost-rem
            if delta<best-1.e-11:
                best=delta;best_j=b;best_dot=dot
        if best_j<0:continue
        b=best_j
        # Exact incremental statistics (Q norms and coordinate sums)
        Q[a]+=xx[i]-2.*da
        Q[b]+=xx[i]+2.*best_dot
        for p in range(indptr[i],indptr[i+1]):
            h=indices[p];v=data[p]
            # Inline dynamic posting updates, including cancellation.
            src=h*k+a; dst=h*k+b
            old=S[src];new=old-v
            if abs(new)<=1e-12:new=0.
            S[src]=new
            if old==0. and new!=0.:
                first=head[h];head[h]=src;prv[src]=-1;nex[src]=first
                if first>=0:prv[first]=src
            elif old!=0. and new==0.:
                prev=prv[src];nxt=nex[src]
                if prev<0:head[h]=nxt
                else:nex[prev]=nxt
                if nxt>=0:prv[nxt]=prev
                nex[src]=-1;prv[src]=-1
            old=S[dst];new=old+v
            if abs(new)<=1e-12:new=0.
            S[dst]=new
            if old==0. and new!=0.:
                first=head[h];head[h]=dst;prv[dst]=-1;nex[dst]=first
                if first>=0:prv[first]=dst
            elif old!=0. and new==0.:
                prev=prv[dst];nxt=nex[dst]
                if prev<0:head[h]=nxt
                else:nex[prev]=nxt
                if nxt>=0:prv[nxt]=prev
                nex[dst]=-1;prv[dst]=-1
        counts[a]-=1;counts[b]+=1;labels[i]=b;moved+=1
    return moved
