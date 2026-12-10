"""v153 unified-method CPU benchmark. Official libraries required in production.
Run smoke local --allow-missing-official to validate the runner without mislabelling
missing external packages as timeouts.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
            'NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import sys, time, json, argparse, hashlib, platform, traceback
from pathlib import Path
import numpy as np,pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans,MiniBatchKMeans
from threadpoolctl import threadpool_limits,threadpool_info
import rda_datasets as ds
from rda_sparse import score as mse
from rda_unified_v154 import fit_path as unified_fit, warmup as unified_warmup, validate_exact_sparse
from cbi_random_init_v150 import make_initials,run_cbi

BUDGETS=(5.,50.,500.,1000.,2000.,10000.,60000.)
# Only one fixed RDA policy per storage type; no dataset-specific tuning.
GRID={
 'smoke': [('RDA',1),('Lloyd',5),('Lloyd',20),('Elkan',20),('MiniBatch',20),('MiniBatchPlus',20),
           ('Emeans','1_auto'),('Emeans','5_auto'),
           ('SparseKmeans_Lloyd',20),('SparseKmeans_Elkan',20)],
 'core': [('RDA',1),('Lloyd',5),('Lloyd',20),('Lloyd',100),('Elkan',20),
          ('MiniBatch',5),('MiniBatch',20),('MiniBatchPlus',20),('MiniBatch',100),
          ('Emeans','1_auto'),('Emeans','5_auto'),('Emeans','20_auto'),
          ('Emeans','80_auto'),('Emeans','5_quality'),('Emeans','20_quality'),
          ('Emeans','5_throughput'),('Emeans','20_throughput'),
          ('SparseKmeans_Lloyd',20),('SparseKmeans_Lloyd',100),
          ('SparseKmeans_Elkan',20)],
}

def _official(fail=True):
    EM=SKL=SKE=None
    errs={}
    try:
        import faiss
        from faiss.contrib.e_means import NumpyEmeans
        if faiss.__version__!='1.16.0':raise RuntimeError('requires Faiss == 1.16.0')
        faiss.omp_set_num_threads(1);EM=NumpyEmeans
    except Exception as e:errs['Emeans']=f'{type(e).__name__}: {e}'
    try:
        from sparsekmeans import LloydKmeans,ElkanKmeans
        from importlib.metadata import version
        if version('sparsekmeans')!='0.3.1':raise RuntimeError('requires SparseKmeans == 0.3.1')
        SKL=LloydKmeans;SKE=ElkanKmeans
    except Exception as e:errs['SparseKmeans']=f'{type(e).__name__}: {e}'
    if fail and errs:raise RuntimeError('Missing official benchmarks; do not count as N/A: '+str(errs))
    return EM,SKL,SKE,errs

def _initial(X,k,seed):
    t0=time.perf_counter()
    rng=np.random.default_rng(seed*1129+43)
    idx=rng.choice(X.shape[0],size=k,replace=False)
    arr=np.ascontiguousarray(X[idx].toarray() if sparse.issparse(X) else X[idx],dtype=np.float32)
    return arr,(time.perf_counter()-t0)*1000.

def _centers_graphblas(obj):
    return np.asarray(obj.centroids.to_dense(fill_value=0),dtype=np.float64)

def _fit_other(fam,iterations,X,k,seed,EM,SKL,SKE):
    is_sparse=sparse.issparse(X)
    if fam=='Emeans' and is_sparse:return None,float('nan'),'UNSUPPORTED_FORMAT'
    if fam.startswith('SparseKmeans') and not is_sparse:return None,float('nan'),'UNSUPPORTED_FORMAT'
    if fam=='Emeans' and EM is None:return None,float('nan'),'MISSING_DEPENDENCY'
    if fam.startswith('SparseKmeans') and SKL is None:return None,float('nan'),'MISSING_DEPENDENCY'
    tick=time.perf_counter()
    if fam.startswith('SparseKmeans'):
        # Official package uses native k-means++ initialization (cannot inject
        # same random centers); its entire fit INCLUDING its initialization is timed.
        cls=SKL if fam.endswith('Lloyd') else SKE
        est=cls(n_clusters=k,max_iter=iterations,n_threads=1,random_state=int(seed),tol=1e-7)
        est.fit(X)
        C=_centers_graphblas(est)
    else:
        C0=None if fam=='MiniBatchPlus' else _initial(X,k,seed)[0]
        if fam in ('Lloyd','Elkan'):
            est=KMeans(n_clusters=k,init=C0,n_init=1,max_iter=iterations,tol=1e-7,
                       algorithm=fam.lower()).fit(X)
            C=est.cluster_centers_
        elif fam in ('MiniBatch','MiniBatchPlus'):
            est=MiniBatchKMeans(n_clusters=k,init=C0 if fam=='MiniBatch' else 'k-means++',
                 n_init=1,max_iter=iterations,batch_size=min(2048,X.shape[0]),
                 random_state=seed,reassignment_ratio=0.,tol=0.,
                 max_no_improvement=None).fit(X)
            C=est.cluster_centers_
        elif fam=='Emeans':
            epoch,law=str(iterations).split('_',1)
            model=EM(X.shape[1],k,nepochs=int(epoch),batch_law=law,seed=seed,capture_assignments=False)
            C,_=model.train(np.ascontiguousarray(X,np.float32),init_centroids=C0)
        else:raise ValueError(fam)
    return np.asarray(C,np.float64),(time.perf_counter()-tick)*1000.,'COMPLETE'

def _fit_rda(X,k,seed,budgets):
    return unified_fit(X,k,seed,budgets)

def _score(X,V,T,C):
    if C is None:return (np.nan,np.nan,np.nan)
    return tuple(mse(Z,C) for Z in (X,V,T))

def evaluate(dataset,seed,grid='smoke',budgets=BUDGETS,allow_missing=False,enabled_methods=None):
    EM,SKL,SKE,errs=_official(fail=not allow_missing)
    X,V,T,k=ds.make_data(dataset,seed)
    meta=dict(dataset=dataset,seed=seed,n=X.shape[0],d=X.shape[1],k=k,
              nnz=int(X.nnz) if sparse.issparse(X) else int(np.count_nonzero(X)),
              storage='CSR' if sparse.issparse(X) else 'dense',
              hashes={q:ds.sha_data(A) for q,A in [('train',X),('val',V),('test',T)]},
              official_package_errors=errs)
    rows=[]
    for fam,it in GRID[grid]:
        method=f'{fam}_{it}' if fam!='RDA' else 'RDA_unified'
        if enabled_methods is not None and method not in enabled_methods:continue
        if fam=='RDA':
            snaps=_fit_rda(X,k,seed,budgets)
            # Score after every fit finishes, not charged to training.
            for b in budgets:
                sn=snaps[b];ready=sn['ready']
                a,v,t=_score(X,V,T,sn['centers']) if ready else (np.nan,)*3
                rows.append(dict(dataset=dataset,seed=seed,method=method,family=fam,budget_ms=b,
                   status='COMPLETE' if ready else 'TIMEOUT',ready=bool(ready),
                   time_ms=sn['time_ms'],train=a,val=v,test=t,
                   stage=sn['stage'],init_included=True))
        else:
            C,tim,status=_fit_other(fam,it,X,k,seed,EM,SKL,SKE)
            a,v,t=_score(X,V,T,C) if C is not None else (np.nan,)*3
            for b in budgets:
                good=status=='COMPLETE' and tim<=b
                actual=status if status!='COMPLETE' else ('COMPLETE' if good else 'TIMEOUT')
                rows.append(dict(dataset=dataset,seed=seed,method=method,family=fam,budget_ms=b,
                  status=actual,ready=bool(good),time_ms=tim if good else np.nan,
                  train=a if good else np.nan,val=v if good else np.nan,test=t if good else np.nan,
                  stage='completed' if good else actual,init_included=True))
    return pd.DataFrame(rows),meta

def _write_atomic(path,content):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.part');tmp.write_text(content);os.replace(tmp,path)

def run(stage='smoke',grid='smoke',root='results',datasets=None,nseed=None,
        allow_missing=False,max_budget=None):
    root=Path(root)
    # Run full 7 checkpoints unless locally restricted for a smoke-test.
    budgets=tuple(b for b in BUDGETS if max_budget is None or b<=max_budget)
    if not budgets:raise ValueError('No valid budgets')
    defaults={'smoke':(945001,1,ds.SMOKE),'pilot':(945101,3,ds.PILOT),
              'confirm':(946001,30,ds.PILOT),'scale':(947001,3,ds.SCALE)}
    seed0,ns,universe=defaults[stage];ns=nseed or ns
    datasets=tuple(datasets or universe)
    if not set(datasets)<=set(ds.ALL):raise ValueError('Unknown dataset')
    plan=None
    if stage=='confirm':
        plan_path=root/'frozen_plan.json'
        if not plan_path.exists():raise RuntimeError('Run pilot and plan first; frozen_plan.json is required')
        plan=json.loads(plan_path.read_text())
        if plan['pilot_grid']!=grid:raise RuntimeError('Confirm GRID must match pilot GRID')
        if not set(datasets)<=set(plan['datasets']):raise RuntimeError('Confirm datasets were not all in frozen pilot')
        if set(range(seed0,seed0+ns)) & set(plan['pilot_seeds']):raise RuntimeError('Seed leakage between pilot and confirm')
    spec=dict(stage=stage,grid=grid,seed0=seed0,nseed=ns,datasets=universe,
              checkpoints=budgets,init_included=True,source='v148 + legacy dynamic indexed exact SSE delta + Metropolis/reheat v154',
              official_required=not allow_missing,sklearn_threads=1,
              unavailable_dependency_is_not_timeout=True,
              frozen_plan_sha256=hashlib.sha256((root/'frozen_plan.json').read_bytes()).hexdigest() if plan else None)
    specpath=root/stage/'spec.json';specpath.parent.mkdir(parents=True,exist_ok=True)
    if specpath.exists() and json.loads(specpath.read_text())!=json.loads(json.dumps(spec)):
        raise RuntimeError('Existing output has incompatible spec; choose another root')
    _write_atomic(specpath,json.dumps(spec,indent=2))
    envfile=root/'environment.json'
    import sklearn
    fingerprints={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
       for name in ('rda_runner.py','rda_unified_v154.py','index_hartigan.py','legacy_inverted.py','rda_sparse.py','rda_datasets.py','v148_full64.py')}
    if envfile.exists():
        old=json.loads(envfile.read_text())
        if old.get('source_sha256')!=fingerprints:
            raise RuntimeError('Source changed within an existing experiment directory; use a new results root')
    else:
        env=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,
          scipy=__import__('scipy').__version__,sklearn=sklearn.__version__,
          threads=threadpool_info(),official=_official(fail=not allow_missing)[3],
          source_sha256=fingerprints)
        _write_atomic(envfile,json.dumps(env,indent=2))
    print('WARM-UP (not timed): compiling native CSR relocation and original dense kernels',flush=True)
    with threadpool_limits(limits=1):
        # Trigger compilation ahead of measured runs.
        print('EXACT CSR CHECK',validate_exact_sparse(),flush=True)
        unified_warmup()
        from cbi_random_init_v150 import run_cbi as cbi_run,make_initials
        x,v,t,k=ds.make_data('digits_k16',944999)
        cc,ss,init_ms=make_initials(x,k,944999,1)
        cbi_run(x,cc,ss,init_ms,(30.,),mode='one')
        for name in datasets:
            for seed in range(seed0,seed0+ns):
                fn=root/stage/'raw'/name/f'{seed}.csv'
                if fn.exists() and fn.with_suffix('.json').exists():
                    print('SKIP',name,seed,flush=True);continue
                print('RUN',stage,name,seed,flush=True)
                try:
                    enabled=None
                    if plan is not None:
                        enabled={'RDA_unified'}
                        for b in plan['budgets_ms']:
                            for family,chosen in plan['selected'].get(name,{}).get(str(b),{}).items():
                                if chosen is not None:enabled.add(chosen)
                    d,meta=evaluate(name,seed,grid,budgets,allow_missing=allow_missing,enabled_methods=enabled)
                    if (d.loc[d.ready,'time_ms']>d.loc[d.ready,'budget_ms']+1e-7).any():raise AssertionError('Deadline violated')
                    if d.loc[~d.ready,['train','val','test']].notna().any().any():raise AssertionError('Invalid N/A scores')
                    _write_atomic(fn,d.to_csv(index=False))
                    _write_atomic(fn.with_suffix('.json'),json.dumps(meta,indent=2))
                except Exception:
                    (root/stage/'errors').mkdir(exist_ok=True,parents=True)
                    (root/stage/'errors'/f'{name}_{seed}.txt').write_text(traceback.format_exc())
                    raise
    print('DONE',stage,flush=True)
    if stage=='pilot':
        required=[root/'pilot'/'raw'/d/f'{s}.csv' for d in universe for s in range(seed0,seed0+ns)]
        if all(p.exists() and p.with_suffix('.json').exists() for p in required):
            _write_atomic(root/'pilot_complete.json',json.dumps(spec,indent=2))
            print('PILOT COMPLETE: all jobs present, eligible for frozen plan',flush=True)
        else:print('PILOT PARTIAL: resume with remaining datasets, no plan yet',flush=True)

def aggregate(root,stage):
    src=list((Path(root)/stage/'raw').rglob('*.csv'))
    if not src:raise RuntimeError('No results found')
    df=pd.concat([pd.read_csv(p) for p in src],ignore_index=True)
    df.to_csv(Path(root)/stage/'all_results.csv',index=False)
    rows=[]
    for (data,seed,budget),g in df.groupby(['dataset','seed','budget_ms']):
        rda=g[g.family=='RDA']; assert len(rda)==1
        rr=rda.iloc[0]
        for fam in ('Lloyd','Elkan','MiniBatch','MiniBatchPlus','Emeans','SparseKmeans_Lloyd','SparseKmeans_Elkan'):
            z=g[g.family==fam]
            if z.empty:continue
            complete=z[z.status=='COMPLETE']
            if not complete.empty:
                # For a budget comparison choose minimum train MSE among completed fits;
                # note: this is exploratory model selection, freeze on PILOT before CONFIRM.
                bb=complete.sort_values(['train','time_ms']).iloc[0]
                if rr.status!='COMPLETE':outcome='RDA_LOSS_TIMEOUT'
                elif all(float(rr[c])<float(bb[c]) for c in ('train','val','test')):outcome='RDA_QUALITY_WIN'
                else:outcome='NO_ALL3_QUALITY_WIN'
                t2=float(bb.time_ms)
            else:
                unsupported=z.status.isin(['UNSUPPORTED_FORMAT','MISSING_DEPENDENCY']).all()
                bb=None;t2=np.nan
                if unsupported:outcome='NOT_COMPARABLE'
                elif rr.status=='COMPLETE' and (z.status=='TIMEOUT').all():outcome='RDA_DEADLINE_WIN'
                else:outcome='UNRESOLVED'
            rows.append(dict(dataset=data,seed=seed,budget_ms=budget,baseline=fam,
                 result=outcome,rda_time=float(rr.time_ms) if rr.ready else np.nan,
                 baseline_time=t2,rda_test=float(rr.test) if rr.ready else np.nan,
                 baseline_test=float(bb.test) if bb is not None else np.nan))
    out=pd.DataFrame(rows);out.to_csv(Path(root)/stage/'comparison.csv',index=False)
    print('RESULT SUMMARY\n',out.groupby(['dataset','budget_ms','result']).size().to_string(),flush=True)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['smoke','pilot','plan','confirm','analyze','scale'],default='smoke')
    p.add_argument('--grid',choices=list(GRID),default='smoke')
    p.add_argument('--root',default='/content/rda_results')
    p.add_argument('--dataset',action='append',default=None)
    p.add_argument('--nseed',type=int)
    p.add_argument('--allow-missing-official',action='store_true')
    p.add_argument('--max-budget',type=float)
    p.add_argument('--aggregate',action='store_true')
    a=p.parse_args()
    if a.aggregate:aggregate(a.root,a.stage)
    elif a.stage=='plan':
        from rda_analysis import freeze_plan
        freeze_plan(a.root)
    elif a.stage=='analyze':
        from rda_analysis import analyze
        analyze(a.root)
    else:run(a.stage,a.grid,a.root,a.dataset,a.nseed,a.allow_missing_official,a.max_budget)
