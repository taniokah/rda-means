"""Independent RC validation. Run from a fresh process against the installed wheel."""
import argparse, hashlib, json, os, platform, time, shutil, csv
from pathlib import Path
import numpy as np
from scipy import sparse
import scipy, sklearn, numba
from sklearn.datasets import load_wine, load_breast_cancer, load_diabetes
from sklearn.preprocessing import StandardScaler
from rda_means import RDAMeans, BudgetExceededError, ResourceLimitError, __version__, _auto
from rda_means.model import execution_context
from rda_means._engine.rda_sparse import score

INITIAL=_auto.INITIAL_STAGES
TARGET={'fast':.05,'balanced':.01,'quality':.001}

def digest(a):
    h=hashlib.sha256();a=sparse.csr_matrix(a);a.sort_indices()
    for v in (a.data,a.indices,a.indptr):h.update(v.tobytes())
    h.update(str(a.shape).encode());return h.hexdigest()

def write(p,o):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(o,sort_keys=True,allow_nan=False));q.replace(p)

def make(name,seed):
    rng=np.random.default_rng(seed)
    if name.startswith('synthetic'):
        n,d,k,rho={'synthetic_small':(600,64,12,.08),'synthetic_sparse':(3000,384,48,.025),'synthetic_dense':(7000,512,64,.45)}[name]
        # New heterogeneous, Student-t noise, lognormal scale, unequal groups.
        centers=rng.normal(size=(k,d))*2
        w=rng.dirichlet(np.full(k,2.)); labels=rng.choice(k,n+max(200,n//2),p=w)
        z=(centers[labels]+rng.standard_t(5,size=(len(labels),d)))*rng.lognormal(0,.2,size=(len(labels),1))
        z[rng.random(z.shape)>=rho]=0
        p=rng.permutation(len(z));a=z[p[:n]];v=z[p[n:n+(len(z)-n)//2]];t=z[p[n+(len(z)-n)//2:]]
    else:
        loader,k={'wine':(load_wine,3),'breast_cancer':(load_breast_cancer,4),'diabetes':(load_diabetes,6)}[name]
        z=loader().data;p=rng.permutation(len(z));n=int(.6*len(z));j=int(.8*len(z));sc=StandardScaler().fit(z[p[:n]])
        a,v,t=(sc.transform(z[i]) for i in (p[:n],p[n:j],p[j:]))
    return np.ascontiguousarray(a,dtype=np.float64),np.ascontiguousarray(v,dtype=np.float64),np.ascontiguousarray(t,dtype=np.float64),k

def run_one(X,V,T,k,seed,kw):
    m=RDAMeans(k,random_state=seed,init='random',**kw);z=time.perf_counter();row={}
    try:
        m.fit(X);r=m.get_execution_report();trained=m.stage_ not in INITIAL
        with execution_context(1):
            row.update(train_mse=float(score(X,m.cluster_centers_)),val_mse=float(score(V,m.cluster_centers_)),test_mse=float(score(T,m.cluster_centers_)))
        if not all(np.isfinite(row[x]) for x in ('train_mse','val_mse','test_mse')):raise RuntimeError('Nonfinite metric')
        row.update(status='TRAINED' if trained else 'INITIAL_ONLY',report=r,selected_backend=m.selected_backend_,threads=m.selected_threads_,selected_mode=r.get('selected_mode'),budget_ms=m.selected_time_budget_ms_,gpu_profile=m.gpu_profile_,parallel_profile=m.parallel_profile_)
    except (BudgetExceededError,ResourceLimitError) as e:row.update(status=type(e).__name__,error=str(e),report=m.get_execution_report())
    except Exception as e:row.update(status='ERROR',error=repr(e),report=m.get_execution_report() if hasattr(m,'execution_report_') else None)
    row['measured_total_ms']=(time.perf_counter()-z)*1000;return row

def flat(row):
    return {k:v for k,v in row.items() if k not in ('report','gpu_profile','parallel_profile')}

def main(a):
    assert __version__=='0.4.1rc1',__version__
    available=_auto.cpu_available();cp,free=_auto.gpu_available() if a.gpu else (None,None)
    gpu=None
    if cp is not None:
        prop=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id);name=prop['name'];gpu=name.decode() if isinstance(name,bytes) else str(name)
    names=['synthetic_small','wine'] if a.profile=='smoke' else ['synthetic_small','synthetic_sparse','synthetic_dense','wine','breast_cancer','diabetes']
    seeds=[978701] if a.profile=='smoke' else [978701,978702,978703]
    threads=sorted({1,min(available,a.max_threads)})
    cpu=platform.processor()
    try:cpu=next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name'))
    except (OSError,StopIteration):pass
    pkg=Path(__import__('rda_means').__file__).parent
    hashes={str(p.relative_to(pkg)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(pkg.rglob('*.py'))}
    contract=dict(version=__version__,source_hashes=hashes,cpu=cpu,gpu=gpu,available_threads=available,threads=threads,names=names,seeds=seeds,reference_ms=a.reference_ms,ram_mib=a.ram_mib,vram_mib=a.vram_mib,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,numba=numba.__version__,python=platform.python_version(),gpu_requested=a.gpu)
    rid=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()[:16];out=Path(a.output)/('rc041_'+rid);out.mkdir(parents=True,exist_ok=True)
    write(out/'contract.json',contract);state=out/'rows.json';rows=json.loads(state.read_text()) if state.exists() else []
    index={r['id']:r for r in rows}
    def obtain(id,meta,X,V,T,k,seed,kw):
        if id not in index:
            r=dict(id=id,**meta,**run_one(X,V,T,k,seed,kw));rows.append(r);index[id]=r;write(state,rows)
            print(id,r['status'],r.get('budget_ms'),r.get('train_mse'),flush=True)
        return index[id]
    # Warm JIT once for each representation; no per-run warmup in timed comparisons.
    tiny=np.random.default_rng(978700).normal(size=(96,12));tiny[abs(tiny)<.5]=0
    for Z in (tiny,sparse.csr_matrix(tiny)):
        warm=run_one(Z,Z,Z,4,978700,dict(time_budget_ms=1000,warmup=True,n_threads=1))
        if warm['status']!='TRAINED':raise RuntimeError('CPU warmup failed: '+str(warm))
    if a.gpu:
        if cp is None:print('CUDA requested, but CuPy/device unavailable. GPU release gate remains open.',flush=True)
        else:
            S=sparse.csr_matrix(tiny)
            for gm in ('index','both'):
                obtain('gpu_smoke_'+gm,dict(dataset='gpu_smoke',policy='gpu_'+gm,origin='csr',seed=978700,max_threads=1),S,S,S,4,978700,dict(backend='csr',device='cuda',gpu_mode=gm,time_budget_ms=2000,n_threads=1,max_memory_mb=a.ram_mib,max_gpu_memory_mb=a.vram_mib,warmup=True))
    for name in names:
        for seed in seeds:
            X,V,T,k=make(name,seed);sha=digest(X)
            for origin in ('dense','csr') if name.startswith('synthetic') else ('dense',):
                A=sparse.csr_matrix(X) if origin=='csr' else X
                for nt in threads:
                    prefix=f'{name}_{seed}_{origin}_{nt}';meta=dict(dataset=name,seed=seed,origin=origin,max_threads=nt,train_sha256=sha,n=X.shape[0],d=X.shape[1],k=k)
                    # Guard comparison is explicit; the auto policies are otherwise fixed.
                    for p,b in [('native5',5),('guard5',5),('native500',500),('rule500',500)]+[(p,'auto') for p in TARGET]:
                        kw=dict(time_budget_ms=b,warmup=False)
                        if p.startswith('native'):kw['n_threads']=1
                        else:kw.update(backend='auto',device='auto',max_threads=nt,max_memory_mb=a.ram_mib,max_gpu_memory_mb=a.vram_mib,max_time_budget_ms=a.reference_ms,policy=p if p in TARGET else 'balanced')
                        r=obtain(prefix+'_'+p,dict(meta,policy=p),A,V,T,k,seed,kw)
                        if p not in TARGET or r['status']!='TRAINED':continue
                        dest=r['selected_backend'];t=r['threads'];Y=sparse.csr_matrix(X) if dest=='csr' else X
                        # Reference uses same format, seed, thread count, and frozen engine.
                        refid=f'{name}_{seed}_reference_{dest}_{t}'
                        ref=obtain(refid,dict(meta,policy='reference',origin=dest,max_threads=t),Y,V,T,k,seed,dict(time_budget_ms=a.reference_ms,n_threads=t,warmup=False))
    pairs=[]
    for r in rows:
        p=r.get('policy')
        if p not in TARGET:continue
        ref=index.get(f"{r['dataset']}_{r['seed']}_reference_{r.get('selected_backend')}_{r.get('threads')}")
        q=dict(id=r['id'],dataset=r['dataset'],origin=r['origin'],seed=r['seed'],max_threads=r['max_threads'],policy=p,target_relative_gap=TARGET[p],status=r['status'],budget_ms=r.get('budget_ms'),reference_status=ref['status'] if ref else None,train_gap=None,target_met=None)
        if r['status']=='TRAINED' and ref and ref['status']=='TRAINED' and ref['train_mse']>0:
            q['train_gap']=r['train_mse']/ref['train_mse']-1;q['target_met']=q['train_gap']<=TARGET[p]
        pairs.append(q)
    def write_csv(path,rs):
        fields=sorted(set().union(*(r.keys() for r in rs))) if rs else ['id']
        with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rs)
    write_csv(out/'runs.csv',[flat(r) for r in rows]);write_csv(out/'policy_reference.csv',pairs)
    summary={p:dict(runs=sum(q['policy']==p for q in pairs),trained=sum(q['policy']==p and q['status']=='TRAINED' for q in pairs),reference_comparable=sum(q['policy']==p and q['target_met'] is not None for q in pairs),target_met=sum(q['policy']==p and q['target_met'] is True for q in pairs)) for p in TARGET}
    result=dict(rows=len(rows),errors=sum(r['status']=='ERROR' for r in rows),gpu_smoke={r['policy']:r['status'] for r in rows if r['dataset']=='gpu_smoke'},policies=summary,reference_ms=a.reference_ms,profile=a.profile)
    write(out/'COMPLETE.json',result);archive=shutil.make_archive(str(out)+'_RESULTS_EXPORT','zip',root_dir=out);print(json.dumps(result,indent=2));print('EXPORT',archive,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--profile',choices=['smoke','confirm'],default='smoke');p.add_argument('--max-threads',type=int,default=8);p.add_argument('--ram-mib',type=float,default=4096);p.add_argument('--vram-mib',type=float,default=4096);p.add_argument('--reference-ms',type=float,default=60000);p.add_argument('--gpu',action='store_true');p.add_argument('--output',default='./rc041_results');main(p.parse_args())
