"""RDA-means v156: two matched initializations across all compatible CPU baselines.

- Random: k sampled training rows, without replacement.
- k-means++: scikit-learn greedy kmeans_plusplus(n_local_trials=None).
- Same initial centroids for every compatible algorithm for each dataset/seed/init.
- Every algorithm pays its OWN initialization and conversion time.
- RDA dense uses original v148 engine; RDA CSR uses v155 corrected indexed engine.
- Checkpoint files are strict time-available solutions; unsupported formats are not timeouts.
- Validation/test are never used in fitting/model selection.
"""
from __future__ import annotations
import os
for envname in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[envname]='1'
import hashlib, json, math, platform, time, sys, traceback
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans, MiniBatchKMeans, kmeans_plusplus
from threadpoolctl import threadpool_limits, threadpool_info
import rda_datasets
from rda_sparse import score
import rda_v154_init_shared as rda_sparse
from cbi_random_init_v150 import run_cbi

BUDGETS=(5.,50.,500.,1000.,2000.,10000.,60000.)
INITS=('random','kmeans++')
# A fixed parameter set per baseline across all datasets; no dataset-specific tuning.
BASELINES=(('Lloyd',20),('Elkan',20),('MiniBatchKMeans',20),('MiniBatchKMeans',100),
           ('e-means',5),('e-means',20),('SparseKmeans-Lloyd',20),('SparseKmeans-Elkan',20))

def shared_centers(X,k,seed,kind):
    """A single initializer and float32 centroid precision shared by ALL baselines.
    Return float64 values EXACTLY representable as float32; data stays in native storage.
    """
    if kind=='random':
        rng=np.random.default_rng(int(seed)*1129+43)
        idx=rng.choice(X.shape[0],k,replace=False)
        C=(X[idx].toarray() if sparse.issparse(X) else X[idx])
    elif kind=='kmeans++':
        C,_=kmeans_plusplus(X,n_clusters=k,random_state=int(seed),n_local_trials=None)
    else:raise ValueError('Use only random or kmeans++')
    return np.ascontiguousarray(C,dtype=np.float32).astype(np.float64)

def hash_centers(C):
    return hashlib.sha256(np.ascontiguousarray(C,dtype=np.float64).tobytes()).hexdigest()

def available_libraries(strict=True):
    libs={};errors={}
    try:
        import faiss
        from faiss.contrib.e_means import NumpyEmeans
        if faiss.__version__!='1.16.0':raise RuntimeError('faiss-cpu==1.16.0 required')
        faiss.omp_set_num_threads(1)
        libs['e-means']=NumpyEmeans
    except Exception as e:errors['e-means']=str(e)
    try:
        from sparsekmeans import LloydKmeans, ElkanKmeans
        import graphblas as gb
        if version('sparsekmeans')!='0.3.1':raise RuntimeError('sparsekmeans==0.3.1 required')
        if not hasattr(LloydKmeans,'_initialize_centroids') or not hasattr(ElkanKmeans,'_initialize_centroids'):
            raise RuntimeError('Private SparseKmeans init API has changed')
        libs.update({'SparseKmeans-Lloyd':LloydKmeans,'SparseKmeans-Elkan':ElkanKmeans,'gb':gb})
    except Exception as e:errors['SparseKmeans']=str(e)
    if strict and errors:raise RuntimeError('Official baselines missing: '+str(errors))
    return libs,errors

def _score_all(X,V,T,centers):
    if centers is None:return [float('nan')]*3
    return [float(score(A,centers)) for A in (X,V,T)]

def fit_rda(X,k,seed,kind,budgets):
    """Return RDA snapshots; initialization always INCLUDED in reported elapsed time."""
    if sparse.issparse(X):
        if not sparse.isspmatrix_csr(X):raise TypeError('RDA sparse requires CSR')
        snaps,_=rda_sparse.sparse_fit_path(X,k,seed,budgets=budgets,
                   start_kind='random_points' if kind=='random' else 'kmeans++',anneal=True)
        return snaps
    # Dense: original v148 search core, common initial C0 chosen by same function.
    t0=time.perf_counter()
    C=shared_centers(X,k,seed,kind)
    initial_ms=(time.perf_counter()-t0)*1000.
    return run_cbi(np.ascontiguousarray(X),[np.ascontiguousarray(C,np.float32)],
                   [int(seed)*193],initial_ms,budgets=budgets,mode='one')

def fit_baseline(X,k,seed,kind,family,iterations,libs):
    """Fit one baseline with its own initialization inside the timer."""
    is_csr=sparse.issparse(X)
    if family=='e-means' and is_csr:
        return None,float('nan'),'UNSUPPORTED_FORMAT',None
    if family.startswith('SparseKmeans') and not is_csr:
        return None,float('nan'),'UNSUPPORTED_FORMAT',None
    if family=='e-means' and family not in libs:
        return None,float('nan'),'MISSING_DEPENDENCY',None
    if family.startswith('SparseKmeans') and family not in libs:
        return None,float('nan'),'MISSING_DEPENDENCY',None
    t0=time.perf_counter()
    used_hash=None
    if family.startswith('SparseKmeans'):
        # Override ONLY the private initialization callback: official update path stays intact.
        gb=libs['gb'];Base=libs[family];audit={}
        class CommonInitSparseKmeans(Base):
            def _initialize_centroids(self,Xgb):
                C0=shared_centers(X,k,seed,kind)
                audit['sha']=hash_centers(C0)
                return gb.io.from_scipy_sparse(sparse.csr_matrix(C0))
        model=CommonInitSparseKmeans(n_clusters=k,n_threads=1,max_iter=int(iterations),
              tol=1e-4,random_state=int(seed),use_gpu=False)
        model.fit(X)
        C=np.asarray(model.centroids.to_dense(fill_value=0),dtype=np.float64)
        used_hash=audit.get('sha')
        if used_hash is None:raise AssertionError('SparseKmeans did not call init callback')
    else:
        C0=shared_centers(X,k,seed,kind)
        used_hash=hash_centers(C0)
        if family in ('Lloyd','Elkan'):
            model=KMeans(n_clusters=k,init=C0,n_init=1,max_iter=int(iterations),
                         tol=1e-7,algorithm=family.lower(),random_state=int(seed))
            model.fit(X);C=np.asarray(model.cluster_centers_,dtype=np.float64)
        elif family=='MiniBatchKMeans':
            model=MiniBatchKMeans(n_clusters=k,init=C0,n_init=1,max_iter=int(iterations),
                  batch_size=min(2048,X.shape[0]),random_state=int(seed),
                  reassignment_ratio=0.,tol=0.,max_no_improvement=None)
            model.fit(X);C=np.asarray(model.cluster_centers_,dtype=np.float64)
        elif family=='e-means':
            X32=np.ascontiguousarray(X,dtype=np.float32)
            model=libs[family](X.shape[1],k,nepochs=int(iterations),batch_law='auto',
                               seed=int(seed),capture_assignments=False)
            C,_=model.train(X32,init_centroids=np.ascontiguousarray(C0,dtype=np.float32))
            C=np.asarray(C,dtype=np.float64)
        else:raise ValueError(family)
    duration=1000.*(time.perf_counter()-t0)
    if C.shape!=(k,X.shape[1]):raise AssertionError(('center shape',C.shape))
    return C,duration,'COMPLETE',used_hash

def evaluate(dataset,seed,budgets=BUDGETS,baselines=BASELINES,strict_official=True):
    libs,errors=available_libraries(strict=strict_official)
    X,V,T,k=rda_datasets.make_data(dataset,seed)
    datastamp={part:rda_datasets.sha_data(A) for part,A in [('train',X),('val',V),('test',T)]}
    rows=[]
    for init in INITS:
        # An UNTIMED hash audit, not a cached initialization used in fitting.
        # Each algorithm independently regenerates its own initial centroids WITHIN its timer.
        expected=hash_centers(shared_centers(X,k,seed,init))
        snaps=fit_rda(X,k,seed,init,budgets)
        for b in budgets:
            s=snaps[b];ok=bool(s['ready']) and float(s['time_ms'])<=b+1e-8
            a,v,t=_score_all(X,V,T,s['centers'] if ok else None)
            rows.append(dict(dataset=dataset,seed=seed,init=init,init_sha256=expected,
                method='RDA',iterations=np.nan,budget_ms=b,
                status='COMPLETE' if ok else 'TIMEOUT',ready=bool(ok),
                time_ms=float(s['time_ms']) if ok else np.nan,
                train=a,val=v,test=t,stage=s.get('stage',''),init_included=True))
        for family,iters in baselines:
            C,dt,status,used_hash=fit_baseline(X,k,seed,init,family,iters,libs)
            if status=='COMPLETE' and used_hash!=expected:
                raise AssertionError((dataset,seed,init,family,'initial centers differ',used_hash,expected))
            a,v,t=_score_all(X,V,T,C) if status=='COMPLETE' else [np.nan]*3
            for b in budgets:
                ok=status=='COMPLETE' and dt<=b
                st=('COMPLETE' if ok else ('TIMEOUT' if status=='COMPLETE' else status))
                rows.append(dict(dataset=dataset,seed=seed,init=init,init_sha256=expected,
                    method=family,iterations=iters,budget_ms=b,status=st,ready=bool(ok),
                    time_ms=dt if ok else np.nan,
                    train=a if ok else np.nan,val=v if ok else np.nan,test=t if ok else np.nan,
                    stage='fit_complete' if ok else st,init_included=True))
    df=pd.DataFrame(rows)
    if (df.loc[df.ready,'time_ms']>df.loc[df.ready,'budget_ms']+1e-8).any():
        raise AssertionError('Invalid deadline')
    return df,dict(dataset=dataset,seed=seed,data_sha256=datastamp,
        n=X.shape[0],d=X.shape[1],k=k,storage='CSR' if sparse.issparse(X) else 'dense',
        package_errors=errors)

def pairwise_outcomes(df):
    """Per budget + seed + init, select the most accurate Train setting PER family.
    Three-MSE quality win and strict time-and-accuracy win are separate.
    """
    rows=[]
    keys=['dataset','seed','init','budget_ms']
    for vals,g in df.groupby(keys):
        ra=g[g.method=='RDA'];assert len(ra)==1
        r=ra.iloc[0]
        for family,z in g[g.method!='RDA'].groupby('method'):
            q=z[z.status=='COMPLETE'].sort_values(['train','time_ms'])
            if not q.empty:
                s=q.iloc[0]
                if r.status!='COMPLETE':state='RDA_TIMEOUT_LOSS'
                else:
                    win=all(float(r[x])<float(s[x]) for x in ('train','val','test'))
                    fast=float(r.time_ms)<float(s.time_ms)
                    state='STRICT_WIN' if win and fast else 'QUALITY_WIN' if win else 'NO_QUALITY_WIN'
            elif (z.status=='UNSUPPORTED_FORMAT').all():state='NOT_COMPARABLE'
            elif (z.status=='MISSING_DEPENDENCY').all():state='MISSING_DEPENDENCY'
            elif r.status=='COMPLETE' and (z.status=='TIMEOUT').all():state='DEADLINE_WIN'
            elif r.status!='COMPLETE' and (z.status=='TIMEOUT').all():state='BOTH_TIMEOUT'
            else:state='RDA_TIMEOUT_LOSS'
            rows.append(dict(zip(keys,vals),baseline=family,outcome=state))
    return pd.DataFrame(rows)

def run(stage='smoke',root='results_v156',datasets=None,seeds=None,max_budget=2000.,strict_official=True):
    DEFAULT={
      'smoke':(('digits_k16','gauss_n1200_d128_k32','csr_n4000_d512_k16_p01','topical_small'),(949001,)),
      'pilot':(tuple(rda_datasets.PILOT),tuple(range(949101,949104))),
      'confirm':(tuple(rda_datasets.PILOT),tuple(range(949501,949531))),
      'scale':(tuple(rda_datasets.SCALE),tuple(range(949901,949904))),
    }
    if stage not in DEFAULT:raise ValueError(stage)
    dflt_d,dflt_s=DEFAULT[stage];datasets=tuple(datasets or dflt_d);seeds=tuple(seeds or dflt_s)
    budgets=tuple(x for x in BUDGETS if x<=float(max_budget))
    if not budgets:raise ValueError('No valid budgets')
    out=Path(root);out.mkdir(parents=True,exist_ok=True)
    spec=dict(stage=stage,datasets=datasets,seeds=seeds,budgets=budgets,inits=INITS,
         baselines=BASELINES,init_included=True,shared_centroids=True,
         init_random='sample K rows without replacement',
         init_plus='greedy scikit-learn kmeans_plusplus with n_local_trials=None',
         note='RDA sparse reassigns to starting centers then recomputes initial means; this internal step is timed',
         versions=dict(numpy=np.__version__,python=sys.version,platform=platform.platform()))
    specpath=out/'spec.json'
    if specpath.exists():
        if json.loads(specpath.read_text())!=json.loads(json.dumps(spec)):
            raise RuntimeError('Incompatible previous experiment. Use new directory.')
    else:specpath.write_text(json.dumps(spec,indent=2,ensure_ascii=False))
    print('Prewarming Numba + GraphBLAS outside timers',flush=True)
    with threadpool_limits(limits=1):
        if not rda_sparse.validate_exact_sparse():raise AssertionError('invalid RDA kernel')
        rda_sparse.warmup()
        # Warm up v148 Numba engine for dense; compile time is environment prep, not training.
        X,V,T,k=rda_datasets.make_data('digits_k16',949000)
        _=fit_rda(X,k,949000,'random',(35.,))
        for ds in datasets:
            for seed in seeds:
                fn=out/stage/'raw'/ds/f'{seed}.csv';meta=fn.with_suffix('.json')
                if fn.exists() and meta.exists():
                    print('SKIP',ds,seed,flush=True);continue
                fn.parent.mkdir(parents=True,exist_ok=True)
                print('RUN',ds,seed,flush=True)
                try:
                    df,info=evaluate(ds,seed,budgets=budgets,strict_official=strict_official)
                    tmp=fn.with_suffix('.csv.tmp');df.to_csv(tmp,index=False);tmp.replace(fn)
                    info['run_spec']=spec
                    tm=meta.with_suffix('.json.tmp');tm.write_text(json.dumps(info,indent=2));tm.replace(meta)
                except Exception:
                    (out/stage/'errors').mkdir(parents=True,exist_ok=True)
                    (out/stage/'errors'/f'{ds}_{seed}.txt').write_text(traceback.format_exc())
                    raise
    files=list((out/stage/'raw').rglob('*.csv'))
    if files:
        result=pd.concat([pd.read_csv(x) for x in files],ignore_index=True)
        result.to_csv(out/stage/'all_results.csv',index=False)
        pairwise_outcomes(result).to_csv(out/stage/'pairwise_outcomes.csv',index=False)
    print('COMPLETED',len(files),'of',len(datasets)*len(seeds),flush=True)
    return out

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['smoke','pilot','confirm','scale'],default='smoke')
    p.add_argument('--root',default='results_v156')
    p.add_argument('--dataset',action='append',default=[])
    p.add_argument('--seed',action='append',type=int,default=[])
    p.add_argument('--max-budget',type=float,default=2000.)
    p.add_argument('--allow-missing-official',action='store_true')
    a=p.parse_args()
    run(a.stage,a.root,datasets=a.dataset or None,seeds=a.seed or None,
        max_budget=a.max_budget,strict_official=not a.allow_missing_official)
