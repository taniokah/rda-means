"""Contiguous, dynamically maintained feature-to-cluster postings for CPU CSR."""
import numpy as np
from numba import njit

# First tested K above the mixed results at 64, not a universal crossover.
PACKED_MIN_CLUSTERS = 128


def select_index(requested, k, values):
    if requested == 'linked':
        return 'linked', 'Linked postings requested.'
    if requested not in ('auto', 'packed'):
        raise ValueError('csr_index must be auto, linked or packed')
    if requested == 'auto' and k < PACKED_MIN_CLUSTERS:
        return 'linked', f'K below {PACKED_MIN_CLUSTERS}.'
    if values.size and values.min() < 0:
        if requested == 'packed':
            raise ValueError("csr_index='packed' requires nonnegative CSR data")
        return 'linked', 'Signed CSR input uses linked postings.'
    if requested == 'packed':
        return 'packed', 'Packed postings requested.'
    return 'packed', f'Nonnegative CSR, K >= {PACKED_MIN_CLUSTERS}.'


@njit(cache=True)
def build(S,k,d,cols):
    # Bound live entries for term h by min(K, document frequency).
    off=np.zeros(d+1,np.int32)
    for h in cols:
        if off[h+1] < k:
            off[h+1] += 1
    for h in range(d):off[h+1]=off[h]+min(k,off[h+1])
    ids=np.empty(off[d],np.int32)
    sums=np.empty(off[d],np.float64)
    end=off[:-1].copy()
    # Only read a position for a live pair.
    pos=np.empty(d*k,np.int32)
    for h in range(d):
        z=off[h]
        for j in range(k-1,-1,-1):
            u=h*k+j
            if S[u]!=0.:
                if z >= off[h+1]:
                    raise FloatingPointError("CSR posting capacity exceeded during rebuild")
                ids[z]=j;sums[z]=S[u];pos[u]=z;z+=1
        end[h]=z
    return off,end,ids,sums,pos

@njit(inline='always')
def change(S,k,h,j,dv,off,end,ids,sums,pos):
    u=h*k+j
    prev=S[u];val=prev+dv
    if abs(val)<=1.e-12:val=0.
    S[u]=val
    if prev==0.:
        if val!=0.:
            t=end[h]
            # Residuals from extreme cancellation must never overrun this list.
            if t >= off[h+1]:
                raise FloatingPointError("CSR posting capacity exceeded. Retry with csr_index='linked'.")
            end[h]=t+1
            ids[t]=j;sums[t]=val;pos[u]=t
    else:
        t=pos[u]
        if val==0.:
            last=end[h]-1
            if t!=last:
                other=ids[last];ids[t]=other;sums[t]=sums[last]
                pos[h*k+other]=t
            end[h]=last
        else:sums[t]=val

@njit(cache=True)
def packed_clear(indptr, indices, data, order, labels,
                           S, counts, Q, xx, k, off, end, ids, sums, pos):
    moved=0;dots=np.zeros(k,np.float64)
    for tt in range(len(order)):
        i=order[tt];a=labels[i]
        if counts[a]<=1:continue
        for j in range(k):dots[j]=0.
        for p in range(indptr[i],indptr[i+1]):
            h=indices[p];v=data[p]
            for z in range(off[h],end[h]):
                j=ids[z]
                dots[j]+=v*sums[z]
        n_a=counts[a];da=dots[a]
        rem=n_a/(n_a-1.)*max(0.,xx[i]+Q[a]/(n_a*n_a)-2.*da/n_a)
        best=0.;best_j=-1;best_dot=0.
        # Evaluate every cluster's no-overlap cost: base plus dot corrections.
        # The public packed route is restricted to nonnegative CSR.
        for b in range(k):
            if b==a or counts[b]==0:continue
            nb=counts[b]
            dot=dots[b]
            new_cost=nb/(nb+1.)*max(0.,xx[i]+Q[b]/(nb*nb)-2.*dot/nb)
            delta=new_cost-rem
            if delta<best-1.e-11:
                best=delta;best_j=b;best_dot=dot
        if best_j<0:continue
        b=best_j
        Q[a]+=xx[i]-2.*da
        Q[b]+=xx[i]+2.*best_dot
        for p in range(indptr[i],indptr[i+1]):
            h=indices[p];v=data[p]
            change(S,k,h,a,-v,off,end,ids,sums,pos)
            change(S,k,h,b, v,off,end,ids,sums,pos)
        counts[a]-=1;counts[b]+=1;labels[i]=b;moved+=1
    return moved
