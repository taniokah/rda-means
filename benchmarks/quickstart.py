"""Direct public API test (not a performance benchmark). Fresh process per mode."""
import argparse,json,os,sys,subprocess
from pathlib import Path

def one(name,threads,out):
    # Set thread environment before numpy/numba import.
    for key in ('RDA_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]=str(threads)
    import numpy as np
    from scipy import sparse
    from rda_means import RDAMeans
    rng=np.random.default_rng(961501);X=rng.normal(size=(180,12));X[abs(X)<1]=0
    if name!='dense':X=sparse.csr_matrix(X)
    kwargs=dict(n_clusters=6,init='k-means++',random_state=961501,time_budget_ms=2000,n_threads=threads,warmup=True)
    if name=='indexed':kwargs['parallel_mode']='indexed'
    if name.startswith('cuda-'):kwargs.update(device='cuda',gpu_mode=name.split('-')[1])
    model=RDAMeans(**kwargs).fit(X)
    assert model.cluster_centers_.shape==(6,12) and model.labels_.shape==(180,) and np.isfinite(model.mse_) and model.time_ms_<=2000+1e-8
    assert np.array_equal(model.labels_,model.predict(X))
    profile=model.gpu_profile_ if name.startswith('cuda-') else model.parallel_profile_ if name=='indexed' else None
    if name.startswith('cuda-'):assert profile and profile['gpu_index_calls']>0,profile
    if name=='cuda-both':assert profile['gpu_candidate_calls']>0,profile
    if name=='indexed':assert profile and profile['parallel_index_calls']>0,profile
    if name=='indexed' and threads>1:assert len(profile['index_unique_worker_ids'])>1,profile
    result=dict(mode=name,threads=threads,status='PASS',mse=float(model.mse_),time_ms=float(model.time_ms_),profile=profile)
    Path(out).write_text(json.dumps(result,indent=2,default=str));print(result,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--threads',type=int,default=1);p.add_argument('--gpu',action='store_true');p.add_argument('--child');a=p.parse_args()
    if a.child:one(a.child,a.threads,a.out);return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    records=[]
    for name,t in [('dense',1),('sparse',1),('indexed',a.threads)]+([('cuda-index',1),('cuda-both',1)] if a.gpu else []):
        f=out/f'{name}.json';f.unlink(missing_ok=True);log=out/f'{name}.log'
        with log.open('w') as l:rc=subprocess.run([sys.executable,'-u',__file__,'--out',str(f),'--child',name,'--threads',str(t)],stdout=l,stderr=subprocess.STDOUT).returncode
        r=json.loads(f.read_text()) if rc==0 and f.exists() else dict(mode=name,threads=t,status='FAILED',exit_code=rc,log=log.name)
        records.append(r);print(name,r['status'],flush=True)
        if r['status']!='PASS':print(log.read_text(errors='replace')[-2500:],flush=True)
    (out/'quickstart_summary.json').write_text(json.dumps(records,indent=2));
    if not all(r['status']=='PASS' for r in records):raise SystemExit(1)
if __name__=='__main__':main()
