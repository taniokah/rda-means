"""Launch via python examples/dense_benchmark.py --suite smoke --out <fresh-or-resume-path>."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
os.environ['NVIDIA_TF32_OVERRIDE']='0'
os.environ['CUPY_TF32']='0'
import argparse,csv,gzip,hashlib,json,platform,sys,time,statistics,traceback
from pathlib import Path
import numpy as np
from rda_means import __version__ as version
from rda_means._engine import rda_datasets as ds, datasets_extended as old, v148_full64 as core
from rda_means._engine.cbi_random_init_v150 import patch_one,run_cbi
from rda_means._engine.rda_matched_init_v157 import shared_centers,hash_centers
from rda_means._engine.dense_cuda import DenseCandidates,MODES
from rda_means._engine.rda_sparse import score
from rda_means.model import execution_context
import sklearn,scipy,numba
HERE=Path(__file__).resolve().parent
def read_cases(name,seed):
    # The GPU-P2 runner's original Digits alias resolves through datasets_extended.
    return old._digits(seed) if name=='digits_k16' else ds.make_data(name,seed)
def atomic(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1))
    temp.replace(path)
def scores(data,c):
    return {m:float(score(x,c)) for m,x in zip(('train','val','test'),data)}
def write_csv(path,rows):
    if not rows:return
    temp=path.with_suffix('.tmp')
    with open(temp,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
    temp.replace(path)
def fixed(X,C0,seed,rank,rounds):
    if rank is not None:rank.reset()
    s=time.perf_counter()
    k=len(C0)
    with patch_one():
        ev,snap,diag=core.fit_path(X,[C0,C0],[seed*193]*2,budgets=(1e9,),
            init_mode='random_single',ranker=rank,chunk=256,greedy_sweeps=4,q_greedy=4,
            qmeta=24,qrepair=16,qrepair_first=8 if k>=64 else 16,qrepair_second=16,
            proposal_fraction=.55,long_schedule='high',ranking_policy='f64',
            max_reheats=rounds,patience=10000,initial_precision='f32',greedy_precision='f32')
    if rank is not None:rank.cp.cuda.get_current_stream().synchronize()
    dt=1000*(time.perf_counter()-s)
    if diag['reheats']!=rounds:raise RuntimeError('fixed run incomplete')
    return dt,snap[-1]['centers'],ev
def profile(r):
    if r is None:return {}
    s=r.report()
    if s['calls'] and not s['gemms']:raise RuntimeError('missing CUDA matrix operation')
    return {**{k:v for k,v in s.items() if k!='stages'},**{'calls_'+k:v for k,v in s['stages'].items()}}
def audit(modes):
    # Detect an unusable GPU, invalid margins or ranking errors before timing.
    X=np.random.default_rng(2407).normal(size=(4129,23))
    S=X[:32].copy();N=np.ones(len(S))
    raw=np.sum(S*S,axis=1)-2*(X@S.T)
    target=np.sort(np.argsort(raw,axis=1)[:,:16])
    for name,rank in modes.items():
        if rank is None:continue
        for phase in ['energy','repair','proposal']:
            out=rank.find(X,S,N,16,phase)
            if phase=='proposal':
                out,margin=out
                np.testing.assert_allclose(margin,np.diff(np.sort(raw)[:,:2],axis=1).ravel(),rtol=1e-9,atol=1e-10)
            np.testing.assert_array_equal(np.sort(out),target)
        xx=X.astype('f');cc=S.astype('f')
        np.testing.assert_array_equal(rank.initial(xx,cc),raw.argmin(1))
        np.testing.assert_array_equal(np.sort(rank.find(xx,cc,N,4,'greedy')),np.sort(np.argsort(raw)[:,:4]))
        z=np.zeros((36,23))
        from rda_means._engine.dense_cuda import host_top
        np.testing.assert_array_equal(rank.find(z,S*0,N,8,'repair'),host_top(np.zeros((36,32)),8))
        if rank.stats['gemms']==0:raise RuntimeError('No dense CUDA operations')
        rank.reset()
def one(name,seed,init,data,k,modes,budgets,rounds,reps,ref):
    X=data[0]
    t=time.perf_counter();C0=shared_centers(X,k,seed,init).astype(np.float32)
    init_ms=(time.perf_counter()-t)*1000
    hashes={m+'_sha256':ds.sha_data(x) for m,x in zip(('train','val','test'),data)}
    hashes['init_sha256']=hash_centers(C0)
    same=all(hashes[j]==ref[j] for j in hashes)
    common=dict(dataset=name,seed=seed,init=init,n=len(X),d=X.shape[1],k=k,
                init_ms=init_ms,archive_match=same,**hashes)
    for rank in modes.values():fixed(X,C0,seed,rank,1)
    order=list(modes)
    rng=np.random.default_rng(seed+int(init=='random')+len(X))
    rows=[];fixed_rows=[];timed=[];records={};centers={}
    for rep in range(reps):
        rng.shuffle(order)
        for m in order:
            r=modes[m]
            dt,c,ev=fixed(X,C0,seed,r,rounds)
            if r is not None and not r.stats['gemms']:raise RuntimeError('CUDA path bypassed')
            fixed_rows.append(dict(**common,method=m,rep=rep,rounds=rounds,wall_ms=dt,
                center_sha256=hash_centers(c),**scores(data,c),**profile(r)))
            if rep==0:
                records[m]=[(x['stage'],x['heat'],int(x['moved']),hash_centers(x['centers'])) for x in ev]
                centers[m]=c.copy()
    for m in modes:
        runs=[x for x in fixed_rows if x['method']==m]
        ref_runs=[x for x in fixed_rows if x['method']=='cpu']
        for a,b in zip(runs,ref_runs):
            a['cpu_over_wall']=b['wall_ms']/a['wall_ms']
            a['test_gain_pct']=100*(1-a['test']/b['test'])
            a['train_gain_pct']=100*(1-a['train']/b['train'])
            a['same_final_as_cpu']=a['center_sha256']==b['center_sha256']
        rows.append(dict(dataset=name,seed=seed,init=init,method=m,archive_match=same,
            median_fixed_speedup=statistics.median(x['cpu_over_wall'] for x in runs),
            median_fixed_wall_ms=statistics.median(x['wall_ms'] for x in runs),
            same_saved_trace_rep0=records[m]==records['cpu'],
            max_abs_center_delta_rep0=float(np.abs(centers[m]-centers['cpu']).max()),
            train_gain_pct=runs[0]['train_gain_pct'],test_gain_pct=runs[0]['test_gain_pct']))
    rng.shuffle(order)
    for m in order:
        r=modes[m]
        if r is not None:r.reset()
        start=time.perf_counter()
        states=run_cbi(np.ascontiguousarray(X),[C0],[seed*193],init_ms,budgets=budgets,mode='one',ranker=r)
        if r is not None:r.cp.cuda.get_current_stream().synchronize()
        dur=init_ms+1000*(time.perf_counter()-start)
        for b in budgets:
            x=states[b];ready=bool(x['ready'])
            trained=ready and x['stage']!='selected_initial_state'
            if ready and x['time_ms']>b+1e-7:raise ValueError('late checkpoint')
            timed.append(dict(**common,method=m,budget_ms=b,stage=x['stage'],ready=ready,trained=trained,
                state_ms=float(x['time_ms']) if ready else None,shared_init_plus_path_ms=dur,
                **(scores(data,x['centers']) if ready else {}),**profile(r)))
    for a in timed:
        b=next(u for u in timed if u['budget_ms']==a['budget_ms'] and u['method']=='cpu')
        if a['trained'] and b['trained']:
            for metric in ('train','val','test'):
                a[metric+'_gain_pct']=100*(1-a[metric]/b[metric])
    return dict(summary=rows,fixed=fixed_rows,timed=timed)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--suite',choices=['smoke','pilot','full'],default='smoke')
    p.add_argument('--out',type=Path,default=Path('dense_results'))
    p.add_argument('--cpu-only',action='store_true',help='diagnostic only, no GPU comparison')
    a=p.parse_args();folder=a.out;folder.mkdir(exist_ok=True,parents=True)
    if a.suite=='smoke':
        names=[ds.PILOT[i] for i in (0,2,10)];seeds=[961501];budgets=(5.,50.,500.,1000.,2000.);rounds=5;reps=1
    else:
        names=list(ds.PILOT[:12 if a.suite=='pilot' else 15])
        seeds=list(range(961501,961502 if a.suite=='pilot' else 961506))
        budgets=(5.,50.,500.,1000.,2000.)+((10000.,60000.) if a.suite=='full' else ())
        rounds=20;reps=3
    modes={'cpu':None}
    cfg=dict(suite=a.suite,version=version,python=platform.python_version(),numpy=np.__version__,
             sklearn=sklearn.__version__,scipy=scipy.__version__,numba=numba.__version__,seeds=seeds,
             data=names,budgets=list(budgets),rounds=rounds,reps=reps,threads=1,
             script_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    cpu=Path('/proc/cpuinfo')
    cfg.update(cpu_model=next((line.split(':',1)[-1].strip() for line in cpu.read_text().splitlines() if line.startswith('model name')),platform.processor()) if cpu.exists() else platform.processor(),
               machine=platform.machine(),system=platform.system(),cpu_count=os.cpu_count(),tf32_override=os.environ['NVIDIA_TF32_OVERRIDE'],
               reference_hash=hashlib.sha256((HERE/'reference.csv.gz').read_bytes()).hexdigest())
    if not a.cpu_only:
        import cupy as cp
        if not cp.cuda.runtime.getDeviceCount():raise RuntimeError('CUDA is required')
        dev=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        cfg.update(gpu=str(dev['name']),cupy=cp.__version__,runtime=int(cp.cuda.runtime.runtimeGetVersion()),
                   driver=int(cp.cuda.runtime.driverGetVersion()))
        modes.update({m:DenseCandidates(m) for m in MODES})
    cfg['modes']=list(modes)
    path=folder/'contract.json'
    if path.exists() and json.loads(path.read_text())!=cfg:raise RuntimeError('Resume contract changed. Use another output directory.')
    atomic(path,cfg)
    with gzip.open(HERE/'reference.csv.gz','rt') as fh:
        refs={(r['dataset'],int(r['seed']),r['init']):r for r in csv.DictReader(fh)}
    expected=len(names)*len(seeds)*2;completed=[];errors=[]
    def save():
        for k in ('fixed','timed','summary'):
            write_csv(folder/(k+'.csv'),[r for x in completed for r in x[k]])
        atomic(folder/'status.json',dict(expected=expected,completed=len(completed),gpu=not a.cpu_only,
            archive_matched=sum(int(x['summary'][0]['archive_match']) for x in completed),
            complete=len(completed)==expected and not errors,errors=errors))
    with execution_context(1):
        audit(modes)
        print('Preflight passed:',cfg,flush=True)
        for name in names:
            for seed in seeds:
                data=None
                for init in ('random','kmeans++'):
                    job=f'{name}_{seed}_{init}';dst=folder/(job+'.json')
                    try:
                        if dst.exists():out=json.loads(dst.read_text())
                        else:
                            if data is None:
                                X,V,T,k=read_cases(name,seed);data=(X,V,T)
                            out=one(name,seed,init,data,k,modes,budgets,rounds,reps,refs[name,seed,init])
                            atomic(dst,out)
                        completed.append(out)
                        print(f'{len(completed)}/{expected}',job,'archive match',out['summary'][0]['archive_match'],
                            'fixed ratios',[(z['method'],round(z['median_fixed_speedup'],3)) for z in out['summary']],flush=True)
                    except Exception as e:
                        errors.append([job,str(e)]);traceback.print_exc()
                        if 'cuda' in str(e).lower() or 'cupy' in str(e).lower():
                            save();raise
                    save()
    if errors:raise RuntimeError('Incomplete run: see status.json and resume in the same directory.')
if __name__=='__main__':main()
