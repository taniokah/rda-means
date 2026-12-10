"""CBI v148 original kernels; random initialisation (one/two starts), strict time accounting.
Pilot experiment. No official faiss. Validation/test always evaluation only.
Every row at a checkpoint is from an event completed before (init+fit) deadline.
"""
import os
for z in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[z] = os.environ.get('RDA_THREADS','1')
import time,sys,argparse
from pathlib import Path
from contextlib import contextmanager
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.cluster import KMeans
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'deps'),str(ROOT/'deps'/'CBI_v132_shortLloyd5'),str(ROOT/'deps'/'CBI_v131_shorttime')]
from reference_run_v147 import ds,score_three
import v148_full64 as cbi
from emeans_faiss_v116_sim import train_em_numpy_sim

BUDGETS=(5.,50.,500.,1000.,2000.)

# Dedicated one-start state, same data representation and exact SSE incremental kernels as v148.
def prep_one(X0,center,seeds,mode,initial_precision='f32'):
    assert mode in ('random_single','random_partition')
    X=np.ascontiguousarray(X0,np.float64);X32=np.ascontiguousarray(X0,np.float32)
    k=len(center[0]);n=len(X)
    if mode=='random_partition':
        labels=np.ascontiguousarray(np.random.default_rng(int(seeds[0])).integers(k,size=n),np.int32)
    else:
        C=np.ascontiguousarray(center[0],np.float32)
        scores=X32@C.T
        scores *= -2.
        scores += np.einsum('ij,ij->i',C,C)[None,:]
        labels=np.ascontiguousarray(np.argmin(scores,axis=1),np.int32)
    S,N,XX=cbi.fused_stats(X,labels,k)
    if np.any(N==0):
        for a in np.flatnonzero(N==0):
            owner=int(np.argmax(N));i=int(np.flatnonzero(labels==owner)[-1]);labels[i]=a
            N[owner]-=1;N[a]+=1
        S,N,XX=cbi.fused_stats(X,labels,k)
    Q=np.einsum('ij,ij->i',S,S)
    # Use sequential indices to avoid a full random permutation/sort at very short budgets.
    order=np.arange(n,dtype=np.int32)
    return (X,X32,XX,labels,S,N,Q,order),0,[float(XX.sum()-np.sum(Q/N))]

@contextmanager
def patch_one():
    old=cbi._prepare_batched
    cbi._prepare_batched=prep_one
    try:yield
    finally:cbi._prepare_batched=old

def make_initials(X,k,seed,nstarts):
    tick=time.perf_counter()
    rng=np.random.default_rng(seed*1129+43)
    cs=[]
    for j in range(nstarts):
        idx=rng.choice(len(X),k,replace=False)
        cs.append(np.ascontiguousarray(X[idx],np.float32))
    initial_ms=1000*(time.perf_counter()-tick)
    ss=[seed*193+j*31 for j in range(nstarts)]
    return cs,ss,initial_ms

def run_cbi(X,cc,ss,init_ms,budgets=BUDGETS,mode='two',chunk=256,q=4):
    allowed=tuple(x-init_ms for x in budgets if x>init_ms)
    if not allowed:return {x:dict(ready=False,time_ms=np.nan,centers=None,stage='init_late') for x in budgets}
    opts=dict(chunk=chunk,greedy_sweeps=4,q_greedy=q,qmeta=24,qrepair=16,
              qrepair_first=(8 if len(cc[0])>=64 else 16),qrepair_second=16,
              proposal_fraction=.55,long_schedule='high',ranking_policy='f64',
              max_reheats=1000,patience=10000,initial_precision='f32',greedy_precision='f32')
    if mode=='two':
        events, snaps, diag=cbi.fit_path(X,cc,ss,budgets=allowed,init_mode='batched_exact',**opts)
    else:
        with patch_one():
            # fit_path requires two starts; the adapter only processes one in init_mode=random_single.
            events,snaps,diag=cbi.fit_path(X,[cc[0],cc[0]],[ss[0],ss[0]],
                 budgets=allowed,init_mode=('random_partition' if mode=='partition' else 'random_single'),**opts)
    it=iter(snaps);out={}
    for b in budgets:
        if b<=init_ms:out[b]=dict(ready=False,time_ms=np.nan,centers=None,stage='init_late');continue
        s=next(it)
        tm=init_ms+float(s['time_ms']) if s['ready'] else np.nan
        good=bool(s['ready']) and tm<=b+1e-7
        out[b]=dict(ready=good,time_ms=tm if good else np.nan,centers=s['centers'] if good else None,stage=s['stage'] if good else 'not_ready')
    return out

def run_lloyd(X,cc,init_ms,max_iter=20):
    tick=time.perf_counter(); Cbest=None; best=float('inf')
    for c in cc:
        model=KMeans(n_clusters=len(c),init=c,n_init=1,max_iter=max_iter,tol=1e-7,algorithm='lloyd').fit(X)
        if model.inertia_<best: Cbest=model.cluster_centers_;best=model.inertia_
    return Cbest,init_ms+1000*(time.perf_counter()-tick)

def run_em(X,cc,ss,init_ms,epoch=20):
    tick=time.perf_counter();Cbest=None; best=float('inf')
    for c,s in zip(cc,ss):
        C,_,_=train_em_numpy_sim(X,c,s,T=epoch,law='auto')
        # train nearest-centroid loss included in timing
        tr=score_three(X,X,X,C)[0]
        if tr<best:Cbest=C;best=tr
    return Cbest,init_ms+1000*(time.perf_counter()-tick)

def main(nseed=3,seed0=913001,maxbudget=2000.,outfile='cbi_random_init_v150.csv'):
    budgets=tuple(b for b in BUDGETS if b<=maxbudget)
    dslist=('digits_k16','gauss_n1200_d128_k32','gauss_n5000_d96_k64')
    modes=('CBI_rand1','CBI_rand2','CBI_partition')
    baselines=('Lloyd_rand1_5','Lloyd_rand1_20','Lloyd_rand2_20','EM_SIM_rand1_20','EM_SIM_rand2_20')
    rows=[]
    def append(name,data,seed,X,V,T,k,tm,budget,centers,stage,init_ms):
        if centers is None:ms=(np.nan,)*3
        else:ms=score_three(X,V,T,centers)
        assert not np.isfinite(tm) or tm<=budget+1e-7
        rows.append(dict(dataset=data,seed=seed,method=name,budget_ms=budget,ready=centers is not None,time_ms=tm,
                         init_ms=init_ms,train=ms[0],val=ms[1],test=ms[2],stage=stage))
    with threadpool_limits(limits=1):
        print('Warming up compilation, not timed...',flush=True)
        for data in (dslist[0],dslist[2]):
            X,V,T,k=ds.make_data(data,seed0-1)
            C1,ss1,im1=make_initials(X,k,seed0-1,1)
            C2,ss2,im2=make_initials(X,k,seed0-1,2)
            for mode,c,s,im in [('one',C1,ss1,im1),('two',C2,ss2,im2),('partition',C1,ss1,im1)]:
                run_cbi(X,c,s,im,(60.,),mode,chunk=256)
            for cnt,c,s,im in [(1,C1,ss1,im1),(2,C2,ss2,im2)]:
                run_lloyd(X,c,im,max_iter=20)
                run_em(X,c,s,im,epoch=20)
        print('Warmup finished.',flush=True)
        for data in dslist:
            for seed in range(seed0,seed0+nseed):
                X,V,T,k=ds.make_data(data,seed)
                # Generate two starts once and count that common operation in each approach.
                C1,ss1,im1=make_initials(X,k,seed,1)
                C2,ss2,im2=make_initials(X,k,seed,2)
                assert np.array_equal(C1[0],C2[0])
                setups={1:(C1,ss1,im1),2:(C2,ss2,im2)}
                for name in modes:
                    mode={'CBI_rand1':'one','CBI_rand2':'two','CBI_partition':'partition'}[name]
                    n=2 if mode=='two' else 1
                    cc,ss,im=setups[n]
                    fit=run_cbi(X,cc,ss,im,budgets,mode=mode)
                    for b in budgets:
                        snap=fit[b]
                        append(name,data,seed,X,V,T,k,snap['time_ms'],b,snap['centers'],snap['stage'],im)
                for name in baselines:
                    n=2 if 'rand2' in name else 1
                    cc,ss,im=setups[n]
                    if name.startswith('Lloyd'):
                        C,tm=run_lloyd(X,cc,im,max_iter=(5 if name.endswith('_5') else 20))
                    else:C,tm=run_em(X,cc,ss,im,epoch=20)
                    for b in budgets:
                        valid=tm<=b
                        append(name,data,seed,X,V,T,k,tm if valid else np.nan,b,C if valid else None,'complete' if valid else 'N/A',im)
                pd.DataFrame(rows).to_csv(outfile,index=False)
                summary=pd.DataFrame(rows)
                z=summary[(summary.dataset==data)&(summary.seed==seed)]
                p=z[z.budget_ms==5.]
                print(f'{data} seed={seed} init1={im1:.3f}ms init2={im2:.3f}ms 5ms '+', '.join(f'{r.method}:{r.time_ms:.3f}' if r.ready else f'{r.method}:N/A' for r in p.itertuples()),flush=True)
    tab=pd.DataFrame(rows)
    print('RESULTS:',len(tab),'rows, ready=',int(tab.ready.sum()),flush=True)
    print(tab[tab.ready].groupby(['dataset','method','budget_ms'])[['time_ms','train','val','test']].mean().round(5).to_string(),flush=True)
    return tab

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--nseed',type=int,default=3);p.add_argument('--seed0',type=int,default=913001);p.add_argument('--maxbudget',type=float,default=2000.);p.add_argument('--out',default='cbi_random_init_v150.csv');a=p.parse_args()
 main(a.nseed,a.seed0,a.maxbudget,a.out)
