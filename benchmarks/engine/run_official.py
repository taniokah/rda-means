"""CBI v148 + random init versus sklearn Lloyd and official Faiss e-means.
Warmup excludes JIT compilation; model init is ALWAYS counted. Budget-missed models are N/A.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS',
          'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse, platform, json, time
from pathlib import Path
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits,threadpool_info
from sklearn import __version__ as SKLEARN_VER
import faiss
from faiss.contrib.e_means import NumpyEmeans
from cbi_random_init_v150 import make_initials,run_cbi,run_lloyd
from reference_run_v147 import ds,score_three

BUDGETS=(5.,50.,500.,1000.,2000.)
DATASETS=('digits_k16','gauss_n1200_d128_k32','gauss_n5000_d96_k64')

def em_official(X,cc,ss,init_ms,epochs=20,law='auto'):
    t0=time.perf_counter(); best=float('inf');centers=None
    if len(cc)==1:
        obj=NumpyEmeans(X.shape[1],len(cc[0]),nepochs=int(epochs),batch_law=law,
                        seed=int(ss[0]),capture_assignments=False)
        C,_=obj.train(np.ascontiguousarray(X,np.float32),init_centroids=np.ascontiguousarray(cc[0],np.float32))
        return C,init_ms+1000.*(time.perf_counter()-t0)
    for c,s in zip(cc,ss):
        obj=NumpyEmeans(X.shape[1],len(c),nepochs=int(epochs),batch_law=law,
                        seed=int(s),capture_assignments=False)
        candidate,_=obj.train(np.ascontiguousarray(X,np.float32),init_centroids=np.ascontiguousarray(c,np.float32))
        # Charge TRAIN-only start selection to runtime.
        tr=score_three(X,X,X,candidate)[0]
        if tr<best:best=tr;centers=candidate
    return centers,init_ms+1000.*(time.perf_counter()-t0)

def run(nseed=3,seedbase=914101,output='official_random_5_50_500_1000_2000.csv',maxbudget=2000.):
    if faiss.__version__!='1.16.0':raise RuntimeError('Requires faiss-cpu==1.16.0, got '+faiss.__version__)
    faiss.omp_set_num_threads(1)
    budgets=tuple(t for t in BUDGETS if t<=maxbudget)
    rows=[]
    def save(model,dsname,seed,im,budget,C,tm,stage,X,V,T):
        okay=C is not None and tm<=budget
        train,val,test=score_three(X,V,T,C) if okay else (np.nan,)*3
        rows.append(dict(dataset=dsname,seed=seed,model=model,budget_ms=budget,
                         ready=okay,time_ms=tm if okay else np.nan,init_ms=im,
                         train=train,val=val,test=test,stage=stage if okay else 'N/A'))
    with threadpool_limits(limits=1):
        print('JIT + Faiss warmup outside training timer...',flush=True)
        for dsname in DATASETS:
            X,V,T,k=ds.make_data(dsname,seedbase-1)
            for ns in (1,2):
                cc,ss,im=make_initials(X,k,seedbase-1,ns)
                run_cbi(X,cc,ss,im,(120.,),mode='one' if ns==1 else 'two')
                run_lloyd(X,cc,im,max_iter=20)
                em_official(X,cc,ss,im,epochs=1)
                em_official(X,cc,ss,im,epochs=20)
        print('Warmup complete.',flush=True)
        for dsname in DATASETS:
            for seed in range(seedbase,seedbase+nseed):
                X,V,T,k=ds.make_data(dsname,seed)
                for ns in (1,2):
                    cc,ss,im=make_initials(X,k,seed,ns)
                    snaps=run_cbi(X,cc,ss,im,budgets,mode='one' if ns==1 else 'two')
                    for b in budgets:
                        s=snaps[b];save('CBI_rand'+str(ns),dsname,seed,im,b,s['centers'],s['time_ms'],s['stage'],X,V,T)
                    for iters in [5,20]:
                        C,tm=run_lloyd(X,cc,im,max_iter=iters)
                        for b in budgets:save('Lloyd_rand'+str(ns)+'_'+str(iters),dsname,seed,im,b,C,tm,'completed',X,V,T)
                    for ep in [1,2,5,10,20]:
                        C,tm=em_official(X,cc,ss,im,epochs=ep)
                        for b in budgets:save('e-means_OFFICIAL_rand'+str(ns)+'_'+str(ep),dsname,seed,im,b,C,tm,'completed',X,V,T)
                pd.DataFrame(rows).to_csv(output,index=False)
                print('Done',dsname,seed,'rows',len(rows),flush=True)
    df=pd.DataFrame(rows)
    assert (df.loc[df.ready,'time_ms']<=df.loc[df.ready,'budget_ms']+1e-7).all()
    assert not df.loc[~df.ready,['train','val','test']].notna().any().any()
    sm=df.groupby(['dataset','model','budget_ms']).agg(n=('ready','sum'),time_ms=('time_ms','mean'),train=('train','mean'),val=('val','mean'),test=('test','mean')).reset_index()
    summary=Path(output).with_name(Path(output).stem+'_summary.csv')
    sm.to_csv(summary,index=False)
    Path(output).with_suffix('.json').write_text(json.dumps(dict(seedbase=seedbase,nseed=nseed,initialization_included=True,
         faiss_version=faiss.__version__,sklearn_version=SKLEARN_VER,python=platform.python_version(),threads=threadpool_info(),
         validation_test_only_for_final_evaluation=True,checkpoint_times_ms=budgets),indent=2,default=str))
    print('Results saved:',output,summary,flush=True)
    return df

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--nseed',type=int,default=3);p.add_argument('--seedbase',type=int,default=914101)
    p.add_argument('--out',default='official_random_5_50_500_1000_2000.csv');p.add_argument('--maxbudget',type=float,default=2000.)
    a=p.parse_args();run(a.nseed,a.seedbase,a.out,a.maxbudget)
