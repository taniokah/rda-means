"""Official Faiss single-CPU benchmark; original v148 / v151 algorithm modules are unmodified.

Journal-grade rules:
 * Every algorithm's random-center generation is INCLUDED in runtime.
 * Numba JIT, dataset downloads, dataset transforms and post-hoc Train/Val/Test
   assessment are EXCLUDED from fitting time, identically for each method.
 * Only checkpoints completed before each time budget are eligible, otherwise N/A.
 * All comparisons use shared random initial centers per dataset/seed/start count.
 * Validation/Test are NEVER inspected during training or pilot plan selection.
 * Official e-means must be faiss-cpu==1.16.0, else HARD FAILURE.
 * Separate smoke/pilot/confirm seeds and immutable experimental configurations.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, sys, time
from pathlib import Path
for z in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
          'NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
 os.environ[z]='1'
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits,threadpool_info
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn import __version__ as sklearn_ver
from cbi_random_init_v150 import make_initials,run_cbi
from reference_run_v147 import score_three,bench
import journal_data as data

BUDGETS=(5.,50.,500.,1000.,2000.)
STAGES={'smoke':(942001,1), 'pilot':(942101,3), 'confirm':(942501,30), 'scale':(943001,5)}

METHOD_GRIDS={
 'quick': {'starts':(1,), 'lloyd':(20,), 'elkan':(), 'minibatch':(), 'em':{'auto':(1,5,20)}},
 'core': {'starts':(1,2), 'lloyd':(5,20), 'elkan':(20,), 'minibatch':(20,),
          'em':{'auto':(1,5,20,40), 'quality':(5,20),'throughput':(5,20)}},
 'full': {'starts':(1,2), 'lloyd':(1,2,5,10,20,40,100), 'elkan':(5,20), 'minibatch':(5,20),
          'em':{'auto':(1,2,5,10,20,40,80), 'quality':(1,2,5,10,20,40,80),
                'throughput':(1,2,5,10,20,40,80)}}
}

def make_models(grid):
 spec=METHOD_GRIDS[grid]; models=[]
 for ns in spec['starts']:
  models.append(dict(name=f'CBI_v148_rand{ns}',family='CBI',starts=ns,setting=None))
  for it in spec['lloyd']:models.append(dict(name=f'Lloyd_rand{ns}_{it}',family='Lloyd',starts=ns,setting=it))
  for it in spec['elkan']:models.append(dict(name=f'Elkan_rand{ns}_{it}',family='Elkan',starts=ns,setting=it))
  for it in spec['minibatch']:models.append(dict(name=f'MiniBatch_rand{ns}_{it}',family='MiniBatch',starts=ns,setting=it))
  for law,epochs in spec['em'].items():
   for ep in epochs:models.append(dict(name=f'OfficialEmeans_{law}_rand{ns}_{ep}',family='Emeans',starts=ns,setting=ep,law=law))
 return models

def get_faiss():
 import faiss
 from faiss.contrib.e_means import NumpyEmeans
 if faiss.__version__!='1.16.0':
  raise RuntimeError('OFFICIAL e-means requires faiss-cpu==1.16.0 (found '+faiss.__version__+')')
 if not NumpyEmeans.__module__.startswith('faiss.contrib.e_means'):
  raise RuntimeError('NumpyEmeans is not official faiss implementation')
 faiss.omp_set_num_threads(1)
 return faiss,NumpyEmeans

def fit_standard(model,X,centers,seeds,init_ms,EM):
 family=model['family'];setting=model['setting'];t0=time.perf_counter()
 besttrain=np.inf; bestcenters=None
 for c,ss in zip(centers,seeds):
  if family in ('Lloyd','Elkan'):
   est=KMeans(n_clusters=len(c),init=c.copy(),n_init=1,max_iter=setting,
              tol=1e-7,algorithm=family.lower()).fit(X)
   C=est.cluster_centers_
  elif family=='MiniBatch':
   est=MiniBatchKMeans(n_clusters=len(c),init=c.copy(),n_init=1,max_iter=setting,
                      random_state=int(ss),batch_size=min(1024,len(X))).fit(X)
   C=est.cluster_centers_
  elif family=='Emeans':
   z=EM(X.shape[1],len(c),nepochs=int(setting),batch_law=model['law'],
        seed=int(ss),capture_assignments=False)
   C,_=z.train(np.ascontiguousarray(X,np.float32),init_centroids=np.ascontiguousarray(c,np.float32))
  else:raise ValueError(family)
  # Train-only selection; selection cost is included in measured time.
  if len(centers)>1:
   tr=bench.mse(X,C)
   if tr<besttrain:besttrain=tr;bestcenters=C
  else:bestcenters=C
 return bestcenters, init_ms+(time.perf_counter()-t0)*1000.

def evaluate_one(dataset,seed,grid,EM):
 arrays=data.make_data(dataset,seed); X,V,T,k=arrays
 manifest=data.manifest_entry(dataset,seed,arrays)
 models=make_models(grid)
 setups={ns:make_initials(X,k,seed,ns) for ns in METHOD_GRIDS[grid]['starts']}
 rows=[]
 # Vary run order within the same dataset/seed, but deterministically.
 order=np.random.default_rng(seed*83+17).permutation(len(models))
 for idx in order:
  m=models[int(idx)]; name=m['name']; fam=m['family'];ns=m['starts']
  centers,seeds,init_ms=setups[ns]
  if fam=='CBI':
   snapshots=run_cbi(X,centers,seeds,init_ms,BUDGETS,
                     mode='one' if ns==1 else 'two')
   for budget in BUDGETS:
    snap=snapshots[budget]
    ready=bool(snap['ready']);C=snap['centers'] if ready else None
    metric=score_three(X,V,T,C) if ready else (np.nan,)*3
    rows.append(dict(dataset=dataset,seed=seed,method=name,family=fam,starts=ns,
      setting='v148',budget_ms=budget,ready=ready,init_ms=init_ms,
      time_ms=snap['time_ms'] if ready else np.nan,full_fit_ms=np.nan,
      train=metric[0],val=metric[1],test=metric[2],
      stage=snap['stage'] if ready else 'N/A'))
  else:
   C,elapsed=fit_standard(m,X,centers,seeds,init_ms,EM)
   # Assessment is after the fitting clock stops, never charged or used to train.
   score=score_three(X,V,T,C)
   for budget in BUDGETS:
    ready=bool(elapsed<=budget)
    rows.append(dict(dataset=dataset,seed=seed,method=name,family=fam,starts=ns,
      setting=str(m['setting']) + ('_'+m['law'] if fam=='Emeans' else ''),
      budget_ms=budget,ready=ready,init_ms=init_ms,
      time_ms=elapsed if ready else np.nan,full_fit_ms=elapsed,
      train=score[0] if ready else np.nan,
      val=score[1] if ready else np.nan,test=score[2] if ready else np.nan,
      stage='completed' if ready else 'N/A'))
 return pd.DataFrame(rows),manifest

def warmup(EM,grid):
 # Compile original Numba variants and initialize official e-means outside fit timer.
 with threadpool_limits(limits=1):
  for dsname in ('digits_k16','gauss_n1200_d128_k32','gauss_n5000_d96_k64'):
   X,V,T,k=data.make_data(dsname,seed=941000)
   for ns in METHOD_GRIDS[grid]['starts']:
    cc,ss,initial_ms=make_initials(X,k,941000,ns)
    run_cbi(X,cc,ss,initial_ms,(700.,),mode='one' if ns==1 else 'two')
    for m in (dict(family='Lloyd',setting=5), dict(family='Emeans',setting=1,law='auto'),
              dict(family='Emeans',setting=1,law='quality'),dict(family='Emeans',setting=1,law='throughput')):
     fit_standard(m,X,cc,ss,initial_ms,EM)

def _write_atomic(df,path):
 path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix('.partial.tmp');df.to_csv(tmp,index=False);os.replace(tmp,path)

def _check_spec(stage_dir,spec):
 path=stage_dir/'run_spec.json'; stage_dir.mkdir(parents=True,exist_ok=True)
 if path.exists():
  saved=json.loads(path.read_text())
  if saved!=spec:raise RuntimeError('Different run specification in existing output directory: '+str(path))
 else:path.write_text(json.dumps(spec,indent=2,ensure_ascii=False))

def _file_digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()

def run(stage,grid='core',only=None,root='journal_results',nseed=None):
 faiss,EM=get_faiss()
 seed0,default=STAGES[stage];ns=default if nseed is None else int(nseed)
 universe=tuple(data.SMOKE if stage=='smoke' else data.SCALE if stage=='scale' else data.CORE)
 datasets=tuple(only or universe)
 if not set(datasets)<=set(universe):raise ValueError('Requested dataset not in stage universe; use --stage scale for large datasets')
 if not set(datasets)<=set(data.ALL):raise ValueError('Invalid datasets: '+str(set(datasets)-set(data.ALL)))
 root=Path(root);root.mkdir(parents=True,exist_ok=True)
 os.environ['SCIKIT_LEARN_DATA']=str((root/'data_cache').resolve())
 (root/'data_cache').mkdir(parents=True,exist_ok=True)
 stage_dir=root/stage
 # Manifest prevents accidental mixing across incompatible seed/grids.
 spec=dict(stage=stage,grid=grid,seed_start=seed0,seeds=ns,datasets=list(universe),
           budgets_ms=list(BUDGETS),init_included=True,init_type='random centers from shared training data',
           v148_original_unchanged=True,official_faiss='1.16.0',model_grid=METHOD_GRIDS[grid])
 spec=json.loads(json.dumps(spec))  # canonicalize tuples into JSON lists for resume checks
 _check_spec(stage_dir,spec)
 envpath=root/'environment.json'
 if not envpath.exists():
  env=dict(python=sys.version,platform=platform.platform(),processor=platform.processor(),
           sklearn=sklearn_ver,faiss=faiss.__version__,numpy=np.__version__,
           threads=threadpool_info(),dataset_preprocessing_outside_fit_timer=True,
           source_sha256={p.name:_file_digest(p) for p in (Path(__file__),Path(__file__).with_name('v148_full64.py'),Path(__file__).with_name('cbi_random_init_v150.py'))})
  envpath.write_text(json.dumps(env,indent=2,default=str))
 print('Warming up original v148 and official Faiss outside fit timer...',flush=True)
 warmup(EM,grid)
 errors=[]
 with threadpool_limits(limits=1):
  for dsname in datasets:
   for seed in range(seed0,seed0+ns):
    job=stage_dir/'raw'/dsname/f'{seed}.csv'
    meta=job.with_suffix('.json')
    if job.exists() and meta.exists():
     print('SKIP complete',dsname,seed,flush=True);continue
    print('RUN',stage,dsname,seed,flush=True)
    try:
     df,provenance=evaluate_one(dsname,seed,grid,EM)
     if not (df.loc[df.ready,'time_ms']<=df.loc[df.ready,'budget_ms']+1e-7).all():
      raise AssertionError('Deadline violation')
     if df.loc[~df.ready,['train','val','test']].notna().any().any():
      raise AssertionError('N/A unexpectedly contains numeric precision')
     _write_atomic(df,job)
     meta.write_text(json.dumps(provenance,indent=2))
     print('DONE',dsname,seed,'rows',len(df),flush=True)
    except Exception as e:
     errors.append((dsname,seed,repr(e)))
     print('ERROR',dsname,seed,repr(e),flush=True)
     # Fail fast: never present partial run as complete; resumption remains possible.
     break
   if errors:break
 all_csv=sorted((stage_dir/'raw').glob('*/*.csv'))
 if all_csv:
  all_df=pd.concat([pd.read_csv(p) for p in all_csv],ignore_index=True)
  _write_atomic(all_df,stage_dir/'raw_all.csv')
  sm=all_df.groupby(['dataset','budget_ms','method','family','starts'],dropna=False).agg(
      n=('ready','sum'), n_seen=('seed','nunique'),time_ms=('time_ms','mean'),
      train=('train','mean'),val=('val','mean'),test=('test','mean')).reset_index()
  _write_atomic(sm,stage_dir/'summary.csv')
 completed={(p.parent.name,int(p.stem)) for p in all_csv if p.with_suffix('.json').exists()}
 expected={(name,seed) for name in universe for seed in range(seed0,seed0+ns)}
 status=dict(stage=stage,complete=(completed==expected),jobs_done=len(completed&expected),
             jobs_expected=len(expected),missing=[list(x) for x in sorted(expected-completed)],errors=errors)
 (stage_dir/'status.json').write_text(json.dumps(status,indent=2))
 print('STATUS',status,flush=True)
 if errors:raise RuntimeError('Dataset/experiment incomplete; see status.json: '+str(errors))
 return status

def make_plan(root='journal_results',pilot='pilot'):
 from journal_analysis import freeze_plan
 return freeze_plan(Path(root),pilot)

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--stage',choices=['prefetch','smoke','pilot','confirm','scale','plan','analyze'],default='smoke')
 ap.add_argument('--grid',choices=list(METHOD_GRIDS),default='core')
 ap.add_argument('--root',default='journal_results')
 ap.add_argument('--dataset',action='append',choices=list(data.ALL))
 ap.add_argument('--nseed',type=int,default=None)
 args=ap.parse_args()
 if args.stage=='prefetch':
  out=data.prefetch_real(str(Path(args.root)/'data_cache'))
  Path(args.root).mkdir(exist_ok=True,parents=True)
  (Path(args.root)/'prefetch.json').write_text(json.dumps(out,indent=2))
  print(json.dumps(out,indent=2));
  if any(x['status']!='ok' for x in out):raise RuntimeError('One or more datasets not yet available. See prefetch.json')
 elif args.stage=='plan':print('FROZEN PLAN',make_plan(args.root))
 elif args.stage=='analyze':
  from journal_analysis import analyze
  analyze(Path(args.root))
 else:run(args.stage,args.grid,args.dataset,args.root,args.nseed)
if __name__=='__main__':main()
