import os,sys,argparse,time,json,traceback,hashlib,platform,inspect
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--threads',type=int,default=1);p.add_argument('--mode',choices=['smoke','demo','pilot','pilot_all','confirm','scale'],required=True);p.add_argument('--out',required=True);p.add_argument('--allow-densify',action='store_true');a=p.parse_args()
for k in ('RDA_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]=str(a.threads)
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
import numpy as np,pandas as pd,numba
from scipy import sparse
from threadpoolctl import threadpool_limits,threadpool_info
from rda_matched_init_v157 import shared_centers,hash_centers,fit_baseline
from rda_means._engine.rda_matched_init_v157 import fit_rda
from rda_hartigan_v158 import fit_hartigan
import rda_datasets as ds
from rda_sparse import score
from sklearn.cluster import KMeans
from importlib.metadata import version
from gpu_p2_cap_search import search_caps
from adaptive_cap_search import adaptive_search, POLICY
from trial_checkpoint import TrialStore
from demo_profile import DEMO_CASES,DEMO_SEED,DEMO_BUDGETS,demo_search
from gpu_p2_fix4_runtime import committed,commit,atomic_json,TritonAudit
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
adaptive=a.mode in ('confirm','scale') and os.environ.get('RDA_CAP_SEARCH')=='adaptive'
if adaptive and not os.environ.get('RDA_CONTRACT_SHA'):raise RuntimeError('Adaptive mode requires runner contract')
method=a.method;resident=method.endswith('-Resident');m=method.removesuffix('-Resident');assert not resident or m in ('e-means-GPU','Flash-KMeans','cuML');faiss_reuse=m=='Faiss-GPU-Reuse';gpu=m in ('Faiss-GPU-Reuse','Faiss-GPU','e-means-GPU','Flash-KMeans','cuML','RDA-GPU-Index','RDA-GPU-Both')
external=m in ('Faiss-GPU-Reuse','Faiss-GPU','e-means-GPU','Flash-KMeans','cuML','e-means-CPU','Faiss-CPU')
budgets=(5.,50.,500.,1000.,2000.,10000.,60000.)
if a.mode=='smoke': cases=['digits_k16','csr_n4000_d512_k16_p01'];seeds=[961001]
elif a.mode=='demo':cases=list(DEMO_CASES);seeds=[DEMO_SEED]
elif a.mode=='pilot':cases=['digits_k16','gauss_n5000_d96_k64','csr_n4000_d512_k16_p01','csr_n20000_d2048_k64_p002'];seeds=list(range(961101,961104))
elif a.mode=='pilot_all':cases=list(ds.PILOT);seeds=list(range(961101,961104))
elif a.mode=='confirm':cases=list(ds.PILOT);seeds=list(range(961501,961531))
else:cases=list(ds.SCALE)+['gpu_dense_100k','gpu_dense_1m','gpu_csr_1m'];seeds=list(range(961701,961706))
if os.environ.get('RDA_CASE_FILTER'):
 requested=json.loads(os.environ['RDA_CASE_FILTER']);assert set(requested)<=set(cases),('Unknown case filter',requested,cases);cases=[x for x in cases if x in requested];assert cases
if os.environ.get('RDA_SEED_FILTER'):
 requested=json.loads(os.environ['RDA_SEED_FILTER']);assert set(requested)<=set(seeds),('Unknown seed filter',requested,seeds);seeds=[x for x in seeds if x in requested];assert seeds
if a.mode=='smoke':budgets=budgets[:3]
elif a.mode=='demo':budgets=DEMO_BUDGETS
if os.environ.get('RDA_UNIFIED_SEEDS'):seeds=json.loads(os.environ['RDA_UNIFIED_SEEDS'])
from portable_config import emeans_policy,emeans_model
emeans_gpu_policy=None
extra_libs={}; patch=None; cp=None;torch=None;faiss=None; reused_resources=None; reused_index=None; resident_X=None

def setup():
 global patch,cp,torch,faiss,Emeans,QuantizedEmeans,NumpyEmeans,flash,KMC,emeans_gpu_policy
 if m.startswith('SparseKmeans'):
  from sparsekmeans import LloydKmeans, ElkanKmeans
  import graphblas as gb
  assert version('sparsekmeans')=='0.3.1'
  extra_libs.update({'SparseKmeans-Lloyd':LloydKmeans,'SparseKmeans-Elkan':ElkanKmeans,'gb':gb})
 if m in ('Faiss-GPU-Reuse','Faiss-GPU','Faiss-CPU','e-means-GPU','e-means-CPU'):
  import faiss
  faiss.omp_set_num_threads(a.threads)
  if m in ('Faiss-GPU','Faiss-GPU-Reuse'):
   assert faiss.__version__=='1.16.0' and hasattr(faiss,'StandardGpuResources') and faiss.get_num_gpus()==1
  if m.startswith('e-means'):
   assert faiss.__version__=='1.16.0'
   if m=='e-means-GPU':from faiss.contrib.e_means import Emeans,QuantizedEmeans
   else:from faiss.contrib.e_means import NumpyEmeans
 if m in ('Flash-KMeans','e-means-GPU'):
  import torch
  assert torch.cuda.is_available() and torch.cuda.device_count()==1
  torch.set_num_threads(a.threads);torch.backends.cuda.matmul.allow_tf32=False
  if m=='e-means-GPU':
   emeans_gpu_policy=emeans_policy('.'.join(map(str,torch.cuda.get_device_capability(0))))
   assert os.environ.get('RDA_EMEANS_GPU_POLICY',emeans_gpu_policy)==emeans_gpu_policy
   print('e-means GPU policy:',emeans_gpu_policy,flush=True)
 if m=='Flash-KMeans':
  from flash_kmeans.kmeans_triton_impl import batch_kmeans_Euclid as flash
  assert 'init_centroids' in inspect.signature(flash).parameters
 if m=='cuML' or m.startswith('RDA-GPU'):
  import cupy as cp
  assert cp.cuda.runtime.getDeviceCount()==1
 if m=='cuML':from cuml.cluster import KMeans as KMC
 if m.startswith('RDA-GPU'):
  from rda_means._engine import rda_v154_init_shared as rda
  from rda_means._engine.rda_gpu_phase1 import GPUParallelPatch
  patch=GPUParallelPatch(rda,index_gpu=True,candidate_gpu=m.endswith('Both'));patch.warmup()

 if m=='RDA-CPU-Parallel':
  from rda_means._engine import rda_v154_init_shared as rda
  from rda_means._engine.rda_v1603_parallel import ParallelPatch
  patch=ParallelPatch(rda,a.threads)

def sync():
 if torch is not None:torch.cuda.synchronize()
 if cp is not None:cp.cuda.runtime.deviceSynchronize()
 # Faiss Kmeans returns host centroids after training; GPU index calls synchronous with host input/output.

from benchmark_inputs import data as _benchmark_data

def data(name,seed):
 fixed_dir=os.environ['RDA_FIXED_INPUT_DIR'] if name in ('mnist_pca96_k64','20news_svd128_k32') else None
 return _benchmark_data(name,seed,fixed_dir)

def support(X):
 csr=sparse.issparse(X)
 if m.startswith('RDA-GPU') or m.startswith('SparseKmeans') or m=='RDA-CPU-Parallel':return ('native_csr' if csr else 'unsupported')
 if m=='Hartigan-fullK' and csr:return 'unsupported'
 if csr and external or csr and m=='cuML':return 'csr_to_dense' if a.allow_densify and X.shape[0]*X.shape[1]*4<=512*1024**2 else 'unsupported'
 return 'native_csr' if csr else 'native_dense'

def prepare_reusable_faiss(X):
 # Separate secondary track: reuse the official resource/index across fits.
 # Input densification, common initializer, index reset and training stay timed.
 global reused_resources,reused_index
 if faiss_reuse:
  if reused_resources is None:reused_resources=faiss.StandardGpuResources()
  if reused_index is None or reused_index.d!=X.shape[1]:
   reused_index=faiss.GpuIndexFlatL2(reused_resources,X.shape[1])

def prepare_resident(X):
 # Separate scenario: the training matrix already lives on device. Common CPU
 # initializer and transfer of its centers are still paid on each timed fit.
 global resident_X
 if not resident:return None
 sync();t=time.perf_counter()
 Z=np.ascontiguousarray(X.toarray() if sparse.issparse(X) else X,dtype=np.float32)
 resident_X=cp.asarray(Z) if m=='cuML' else torch.as_tensor(Z,device='cuda')
 sync();return (time.perf_counter()-t)*1000

def fit(X,k,seed,kind,it):
 if m=='MiniBatchKMeans' or m.startswith('SparseKmeans'):
  C,dt,status,h=fit_baseline(X,k,seed,kind,m,it,extra_libs)
  assert status=='COMPLETE'
  return C,dt,h,dict(elapsed_ms=dt,actual_iterations=None,official_early_stop=False)
 # All timings are synchronized wall-clock; model selection/scoring is outside.
 sync();t=time.perf_counter();C0=shared_centers(X,k,seed,kind);h=hash_centers(C0)
 t_init=time.perf_counter();prep_end=t_init;train_start=t_init;train_end=t_init
 actual=None; early=False; recipe=None
 if m in ('Lloyd','Elkan'):
  km=KMeans(n_clusters=k,init=C0,n_init=1,max_iter=int(it),tol=1e-7,algorithm=m.lower(),random_state=seed)
  train_start=time.perf_counter();km.fit(X);train_end=time.perf_counter();C=km.cluster_centers_
  actual=int(km.n_iter_);early=actual<int(it)
 else:
  Z=resident_X if resident else np.ascontiguousarray(X.toarray() if sparse.issparse(X) else X,dtype=np.float32);I=np.ascontiguousarray(C0,dtype=np.float32)
  if m.startswith('Faiss-'):
   if faiss_reuse:
    assert reused_index is not None and reused_index.d==Z.shape[1]
    reused_index.reset()
    km=faiss.Clustering(Z.shape[1],k);km.niter=int(it);km.nredo=1;km.seed=seed;km.max_points_per_centroid=Z.shape[0]
    faiss.copy_array_to_vector(I.ravel(),km.centroids)
    prep_end=time.perf_counter();train_start=prep_end;km.train(Z,reused_index);train_end=time.perf_counter()
    C=faiss.vector_float_to_array(km.centroids).reshape(k,Z.shape[1]);actual=int(km.iteration_stats.size())
   else:
    km=faiss.Kmeans(Z.shape[1],k,niter=int(it),nredo=1,seed=seed,gpu=m.endswith('GPU'),max_points_per_centroid=Z.shape[0])
    prep_end=time.perf_counter();train_start=prep_end;km.train(Z,init_centroids=I);train_end=time.perf_counter();C=km.centroids
    actual=len(km.iteration_stats)
   early=0<actual<int(it)
  elif m=='e-means-CPU':
   km=NumpyEmeans(Z.shape[1],k,nepochs=it,batch_law='auto',seed=seed,capture_assignments=False)
   prep_end=time.perf_counter();train_start=prep_end;C,_=km.train(Z,init_centroids=I);train_end=time.perf_counter();recipe=getattr(km,'recipe',None)
  elif m=='e-means-GPU':
   z=Z if resident else torch.as_tensor(Z,device='cuda');i=torch.as_tensor(I,device='cuda');km=emeans_model(emeans_gpu_policy,Emeans,QuantizedEmeans,Z.shape[1],k,nepochs=it,batch_law='auto',seed=seed,capture_assignments=False)
   sync();prep_end=time.perf_counter();train_start=prep_end;C,_=km.train(z,init_centroids=i);sync();train_end=time.perf_counter();C=C.detach().cpu().numpy();recipe=getattr(km,'recipe',None)
  elif m=='Flash-KMeans':
   torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);z=Z if resident else torch.as_tensor(Z,device='cuda');i=torch.as_tensor(I,device='cuda')
   sync();prep_end=time.perf_counter();train_start=prep_end;_,C,actual=flash(z[None],k,max_iters=int(it),tol=1e-7,init_centroids=i[None],verbose=False);sync();train_end=time.perf_counter();C=C[0].detach().cpu().numpy();actual=int(actual);early=actual<int(it)
  elif m=='cuML':
   z=Z if resident else cp.asarray(Z);i=cp.asarray(I);km=KMC(n_clusters=k,init=i,n_init=1,max_iter=int(it),tol=1e-7,random_state=seed,output_type='cupy')
   sync();prep_end=time.perf_counter();train_start=prep_end;km.fit(z);sync();train_end=time.perf_counter();C=cp.asnumpy(km.cluster_centers_)
   if getattr(km,'n_iter_',None) is not None:actual=int(km.n_iter_);early=0<actual<int(it)
  else:raise ValueError(m)
 sync();C=np.array(C,dtype=np.float64,copy=True);end=time.perf_counter();dt=(end-t)*1000
 assert C.shape==(k,X.shape[1]) and np.isfinite(C).all()
 # For sklearn, model setup is included in preparation. The fit API may
 # internally copy input or initialize workspaces; these are not pure kernels.
 meta=dict(elapsed_ms=dt,init_ms=(t_init-t)*1000,prep_ms=(train_start-t_init)*1000,
           fit_api_ms=(train_end-train_start)*1000,output_ms=(end-train_end)*1000,
           actual_iterations=actual,official_early_stop=early,recipe=recipe)
 return C,dt,h,meta

def rda_fit(X,k,seed,kind,bs):
 if patch:patch.activate()
 try:return fit_hartigan(X,k,seed,kind,bs,variant=m) if m.startswith('Hartigan-') else fit_rda(X,k,seed,kind,bs)
 finally:
  if patch:patch.deactivate();sync()

def signatures():
 from numba.core.dispatcher import Dispatcher
 return {f'{mn}.{fn}':sorted(map(str,obj.signatures)) for mn,mod in list(sys.modules.items()) if mod is not None and (mn.startswith(('rda_','legacy_inverted','index_hartigan','cbi_','v148','v146','v145','v135','v132','fast_select'))) for fn,obj in vars(mod).items() if isinstance(obj,Dispatcher)}

def run():
 setup();numba.set_num_threads(a.threads)
 audit=TritonAudit() if m=='e-means-GPU' and emeans_gpu_policy=='triton_default' and os.environ.get('RDA_WARMUP_POLICY','audit')=='audit' else None
 if audit is not None:print('Triton audit',audit.active,audit.reason,flush=True)
 meta=dict(method=method,threads=a.threads,mode=a.mode,resident_track=resident,platform=platform.platform(),python=sys.version,threadpools=threadpool_info(),packages={})
 for pkg in ('numpy','scikit-learn','numba','torch','triton','faiss-cpu','faiss-gpu-cu12','faiss-gpu','flash-kmeans','cuml-cu12','cuml-cu13','cupy-cuda12x','cupy-cuda13x'):
  try:meta['packages'][pkg]=version(pkg)
  except Exception:pass
 if faiss is not None:meta['faiss_actual']=dict(version=faiss.__version__,module=faiss.__file__)
 meta['cap_search']=POLICY if adaptive else 'legacy_or_limited'
 meta['emeans_gpu_policy']=emeans_gpu_policy
 meta['triton_audit']=dict(active=audit.active,reason=audit.reason) if audit else None
 atomic_json(out/'environment.json',meta)
 total=len(cases)*len(seeds);done=sum(committed(out,n,s) for n in cases for s in seeds);new_done=0;worker_start=time.monotonic()
 for name in cases:
  for seed in seeds:
   target=out/f'{name}_{seed}.csv'
   # Resume only checksum-committed dataset/seed pairs under the run contract.
   if committed(out,name,seed):
    print('RESUME SKIP',m,a.threads,name,seed,flush=True);continue
   print(m,a.threads,'BEGIN',name,seed,f'{done}/{total}',flush=True)
   for suffix in ('_commit.json','_profile.json','_cap_audit.json','_resource.json','.csv'):
    (out/f'{name}_{seed}{suffix}').unlink(missing_ok=True)
   if name.startswith(('mnist_','covtype_','20news_','rcv1_')) and os.environ.get('RDA_DATA_PREP_LOCK'):
    import fcntl
    with open(os.environ['RDA_DATA_PREP_LOCK'],'a') as lock:
     fcntl.flock(lock,fcntl.LOCK_EX)
     with threadpool_limits(limits=1):X,V,T,k=data(name,seed)
   else:
    with threadpool_limits(limits=1):X,V,T,k=data(name,seed)
   track=support(X);rows=[];profile=[];cap_audit=[]
   resident_setup_ms=None
   if track!='unsupported':
    prepare_reusable_faiss(X);resident_setup_ms=prepare_resident(X)
   hashes={f'{n}_sha256':ds.sha_data(z) for n,z in [('train',X),('val',V),('test',T)]}
   for kind in ('random','kmeans++'):
    if name in ('mnist_pca96_k64','20news_svd128_k32'):
     ref=json.loads((Path(os.environ['RDA_FIXED_INPUT_DIR'])/f'{name}_{seed}.json').read_text())
     assert ref['hashes']==hashes and ref[kind]==hash_centers(shared_centers(X,k,seed,kind)), 'Common input mismatch before training'
    expected=hash_centers(shared_centers(X,k,seed,kind));base=dict(dataset=name,seed=seed,init=kind,method=method,threads=a.threads,format=track,execution_track=('device_resident_input' if resident else 'reused_faiss_resources' if faiss_reuse else 'end_to_end'),resident_setup_ms=resident_setup_ms,init_sha256=expected,n=X.shape[0],d=X.shape[1],k=k,**hashes)
    def add(C,dt,stage,it,status='COMPLETE',only=None,meta=None):
     good=C is not None and status=='COMPLETE' and np.isfinite(dt)
     if good: assert np.isfinite(C).all()
     metrics=[score(z,C) for z in (X,V,T)] if good and dt<=max(budgets)+1e-8 else [np.nan]*3
     for b in budgets if only is None else [only]:
      ready=good and dt<=b+1e-8
      rows.append(dict(**base,**{key:(meta or {}).get(key) for key in ('init_ms','prep_ms','fit_api_ms','output_ms','actual_iterations','official_early_stop')},budget_ms=b,iterations=it,stage=stage,status='COMPLETE' if ready else ('TIMEOUT' if status=='COMPLETE' else status),ready=ready,time_ms=dt if ready else np.nan,fit_elapsed_ms=dt,train=metrics[0] if ready else np.nan,val=metrics[1] if ready else np.nan,test=metrics[2] if ready else np.nan))
    if track=='unsupported':add(None,np.nan,'unsupported',-1,'UNSUPPORTED_FORMAT');continue
    if m.startswith(('RDA','Hartigan-')) and sparse.issparse(X):
     # Check the initializer on the exact float64 canonical layout the frozen CSR engine uses.
     Xcheck=X.astype(np.float64,copy=True);Xcheck.sum_duplicates();Xcheck.sort_indices()
     assert hash_centers(shared_centers(Xcheck,k,seed,kind))==expected, 'CSR engine initializer differs from common C0'
     del Xcheck
    # warm up both init paths and exact input shape outside timed runs; repeated RDA paths cover JIT compilation.
    if m.startswith(('RDA','Hartigan-')):
     for _ in range(2):rda_fit(X,k,seed,kind,(2000.,))
    else:
     for _ in range(2):fit(X,k,seed,kind,1)
    sig0=signatures()
    # Shared initialized solution is independent, NOT a library fit; secondary metric only.
    t=time.perf_counter();I=shared_centers(X,k,seed,kind);dt=(time.perf_counter()-t)*1000;assert hash_centers(I)==expected;add(I,dt,'INIT_ONLY_SHARED_NOT_OFFICIAL_FIT',0)
    if m.startswith(('RDA','Hartigan-')):
     if patch:patch.reset()
     s=rda_fit(X,k,seed,kind,budgets)
     for b in budgets:
      z=s[b];add(z['centers'] if z['ready'] else None,float(z['time_ms']),z['stage'],-1,only=b)
     if patch:
      rep=patch.report();profile.append(dict(init=kind,**rep))
      if any(z['ready'] for z in s.values()):assert any(v>0 for key,v in rep.items() if key.endswith('calls') and isinstance(v,(int,float)))
      if m=='RDA-CPU-Parallel' and a.threads>1 and rep['parallel_index_calls']>0 and X.shape[1]>=a.threads:assert len(rep['index_unique_worker_ids'])>1
    else:
     store=TrialStore(out/'trials',dict(contract=os.environ.get('RDA_CONTRACT_SHA'),protocol=POLICY,method=method,threads=a.threads,dataset=name,seed=seed,init=kind,init_sha256=expected,**hashes)) if adaptive else None
     active=out/'active_trial.json'
     def probe(it):
      if store is not None:
       cached=store.load(it)
       if cached is not None:
        timing=cached['timing']
        if timing.get('censored'):add(None,np.nan,'OFFICIAL_FIT',it,'TRIAL_WALL_TIMEOUT')
        else:rows.extend(cached['rows'])
        print('TRIAL_REUSE',m,a.threads,name,seed,kind,'cap',it,'ms',timing.get('elapsed_ms'),flush=True)
        return timing
       store.start(active,it)
       print('TRIAL_BEGIN',m,a.threads,name,seed,kind,'cap',it,flush=True)
      row_start=len(rows)
      # e-means' epoch-dependent recipe can change GPU kernel shapes. Warm
      # that exact recipe once, separately from the timed fit. No scores.
      def call():
       result=fit(X,k,seed,kind,it);assert result[2]==expected;return result
      timing=dict(warmup_policy='standard',exact_recipe_warmup_ms=None,jit_cache_misses=None,discarded_attempts=0)
      if m=='e-means-GPU' and audit is not None:
       (C,dt,h,meta),timing=audit.measured(call)
      elif m=='e-means-GPU':
       _,warm_ms,_,_=call();C,dt,h,meta=call();timing.update(warmup_policy='exact_legacy',exact_recipe_warmup_ms=warm_ms,discarded_attempts=1)
      else:C,dt,h,meta=call()
      add(C,dt,'OFFICIAL_FIT' if m not in ('Lloyd','Elkan') else 'SKLEARN_FIT',it,meta=meta)
      meta.update(timing)
      if store is not None:
       # Never checkpoint JIT-contaminated records. The normal final audit is retained.
       sig_now=signatures()
       if any(set(vals)-set(sig0.get(key,[])) for key,vals in sig_now.items()):raise RuntimeError('JIT signatures changed inside timed probe; no checkpoint accepted')
       store.save(it,meta,rows[row_start:]);active.unlink(missing_ok=True)
      print(m,a.threads,name,seed,kind,'cap',it,'ms',round(dt,3),'actual',meta['actual_iterations'],flush=True)
      return meta
     report=demo_search(probe,search_caps,fractional=m.startswith('e-means')) if a.mode=='demo' else search_caps(probe,budgets,fractional=m.startswith('e-means'),grid=(1,2,5),refine=0) if a.mode=='smoke' else adaptive_search(probe,budgets,fractional=m.startswith('e-means')) if adaptive else search_caps(probe,budgets,fractional=m.startswith('e-means'))
     cap_audit.append(dict(init=kind,**report))
     atomic_json(out/f'{name}_{seed}_cap_audit.json',cap_audit)
     if not report['search_complete']:print('DEMO: bounded grid exhausted; not full research coverage' if a.mode=='demo' else 'WARNING: adaptive watchdog-censored trial; inspect coverage' if adaptive else 'WARNING: cap search safety guard reached; unresolved coverage',flush=True)
    sig1=signatures();new={key:[x for x in vals if x not in sig0.get(key,[])] for key,vals in sig1.items()};new={key:vals for key,vals in new.items() if vals}
    if new:
     (out/f'{name}_{seed}_{kind}_jit_error.json').write_text(json.dumps(new,indent=2));raise RuntimeError('JIT signatures changed inside timed run; do not use this job')
   assert hashes=={f'{n}_sha256':ds.sha_data(z) for n,z in [('train',X),('val',V),('test',T)]}, 'Input mutated by method'
   df=pd.DataFrame(rows);assert (df.loc[df.ready,'time_ms']<=df.loc[df.ready,'budget_ms']+1e-8).all();assert not df.loc[~df.ready,['train','val','test']].notna().any().any();tmp=target.with_suffix('.csv.tmp');df.to_csv(tmp,index=False);os.replace(tmp,target)
   if profile:atomic_json(out/f'{name}_{seed}_profile.json',profile)
   import resource
   atomic_json(out/f'{name}_{seed}_resource.json',dict(session_id=os.environ.get('RDA_SESSION_ID'),worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,mode=a.mode,threads=a.threads))
   commit(out,name,seed)
   print(m,a.threads,name,seed,'complete',len(df),flush=True)
   done+=1;new_done+=1;elapsed=time.monotonic()-worker_start
   print('PROGRESS',m,a.threads,f'{done}/{total}',f'worker_remaining_est_s={elapsed/new_done*(total-done):.1f}',flush=True)
 assert all(committed(out,name,seed) for name in cases for seed in seeds)
 (out/'SUCCESS').write_text('complete\n')
if __name__=='__main__':
 try:
  with threadpool_limits(limits=a.threads):run()
 except Exception:
  (out/'ERROR.txt').write_text(traceback.format_exc());raise
