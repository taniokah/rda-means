"""Independent approximate NumPy emulation of Faiss v1.16.0 NumpyEmeans.

Referenced code: https://raw.githubusercontent.com/facebookresearch/faiss/v1.16.0/contrib/e_means/base.py
https://raw.githubusercontent.com/facebookresearch/faiss/v1.16.0/contrib/e_means/e_means.py

This is NOT official Faiss. Closest-centroid assignment replaces faiss.knn with
NumPy FP32 matrix multiplication. Rounding or ties can cause differences; Python
wall-clock timings are not directly comparable to Faiss optimized native CPU.
"""
import math
import time
import numpy as np

_BATCH_LAWS={"throughput": (0.035134,0.134749,0.876473,0.813344),
             "quality": (0.00439175,0.134749,0.876473,0.813344)}
_ALPHA_LAW=(0.8244,-0.4617,0.9003,-0.4498,-0.1057)

def _round_power_of_two(value):
    if value <= 1:return 1
    low=2**int(math.floor(math.log2(value)))
    high=2*low
    return low if value/low < high/value else high

def recipe(n,d,k,T,law):
    resolved="quality" if law=="auto" and d<=16 else "throughput" if law=="auto" else law
    coef,bk,bn,bt=_BATCH_LAWS[resolved]
    B=_round_power_of_two(coef*k**bk*n**bn*T**bt)
    if resolved=="throughput":B=min(B,_round_power_of_two(n/2))
    else:B=min(B,n//2)
    B=max(1,min(B,n))
    ca,ak,ab,an,at=_ALPHA_LAW
    alpha0=float(np.clip(ca*k**ak*B**ab*n**an*T**at,1e-4,1.))
    whole=math.floor(T);rem=int(round((T-whole)*n))
    rows=[rem] if whole==0 else [n]*(whole-1)+([rem] if rem else [])+[n]
    total_steps=sum((r+B-1)//B for r in rows)
    return dict(B=B,alpha0=alpha0,rows=rows,total_steps=total_steps,law=resolved)

def assign_fp32(x,centroids):
    # Faiss computes exact FP32 L2 search; here use float32 BLAS distances.
    # float32 matrix products and float32 scores keep consistent numeric units.
    x=np.ascontiguousarray(x,np.float32)
    C=np.ascontiguousarray(centroids,np.float32)
    dist=np.sum(C*C,axis=1,dtype=np.float32)[None,:]
    dist=dist-2.0*(x @ C.T)
    # x norm common to all centroids; omitted from argmin.
    return np.argmin(dist,axis=1).astype(np.int64)

def train_em_numpy_sim(x, init_centroids, seed, T=20,law='auto'):
    n,d=x.shape;k=len(init_centroids)
    x=np.ascontiguousarray(x,np.float32)
    C=np.ascontiguousarray(init_centroids,np.float32).copy()
    cfg=recipe(n,d,k,int(T),law)
    B=cfg['B'];alpha0=cfg['alpha0'];total_steps=cfg['total_steps']
    rng=np.random.RandomState(int(seed))
    usage=np.full(k,2.**-16,dtype=np.float32)
    sign=np.ones(d,dtype=np.float32);sign[1::2]=-1
    offset=np.float32(1e-4)*sign
    ticks=time.perf_counter()
    step=0; splits=0
    for ep,rows in enumerate(cfg['rows']):
        order=np.random.RandomState((int(seed)*1000003+ep)%2**32).permutation(n)
        is_last=(ep == len(cfg['rows'])-1)
        if is_last:
            last_sums=np.zeros_like(C)
            last_counts=np.zeros(k,dtype=np.float64)
        for begin in range(0,rows,B):
            batch=x[order[begin:min(begin+B,rows)]]
            labels=assign_fp32(batch,C)
            # Match Faiss v1.16.0 FP32 add.at batching.
            sums=np.zeros((k,d),dtype=np.float32)
            counts=np.bincount(labels,minlength=k).astype(np.float32)
            np.add.at(sums, labels, batch)
            if is_last:
                last_sums += sums
                last_counts += counts
            cosine=.5*(1.+math.cos(math.pi*min(step,total_steps)/max(1,total_steps)))
            alpha=alpha0*(.1+.9*cosine)
            decay=1-alpha
            selected=counts>0
            usage *= decay
            mass = usage[selected] + alpha*counts[selected]
            mean = sums[selected]/counts[selected,None]
            weight=alpha*counts[selected]/mass
            pos=C[selected]+weight[:,None]*(mean-C[selected])
            pos[weight==1]=mean[weight==1]
            C[selected]=pos
            usage[selected]=mass
            if (step+1)%5==0:
                # Faiss picks donor centroids by Gumbel-ranking mass-weighted sample.
                total=usage.sum(dtype='float32')
                threshold=np.divide(np.multiply(total,np.float32(.1),dtype='float32'),np.float32(k),dtype='float32')
                unused=usage < threshold
                donors=(~unused)&(usage>0)
                nsplit=min(int(unused.sum()),int(donors.sum()))
                if nsplit:
                    uniform=np.maximum(rng.random_sample(k),np.finfo('float64').tiny)
                    keys=np.full(k,-np.inf)
                    keys[donors]=np.log(usage[donors])-np.log(-np.log(uniform[donors]))
                    source=np.argsort(keys)[-nsplit:][::-1]
                    target=np.flatnonzero(unused)[:nsplit]
                    csource=C[source]
                    donor_c=csource*(1-offset)
                    child_c=csource*(1+offset)
                    collapsed=(donor_c==child_c).all(axis=1)
                    value=child_c[:,0]
                    with np.errstate(over='ignore'):
                        neighbor=np.nextafter(value,np.float32(np.inf))
                    neighbor=np.where(np.isfinite(neighbor),neighbor,np.nextafter(value,np.float32(-np.inf)))
                    child_c[:,0]=np.where(collapsed,neighbor,value)
                    half_usage=usage[source]/2
                    usage[source]=half_usage
                    C[source]=donor_c
                    usage[target]=half_usage
                    C[target]=child_c
                    splits+=len(source)
            step +=1
    nonempty=last_counts>0
    C[nonempty] = last_sums[nonempty]/last_counts[nonempty,None].astype('float32')
    elapsed=(time.perf_counter()-ticks)*1000
    return C,elapsed,dict(**cfg,steps=step,splits=splits)
