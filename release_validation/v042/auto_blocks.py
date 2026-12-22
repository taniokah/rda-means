"""S12. Paired CPU vs Rank (4096, 8192, auto), one host thread."""
import dense_benchmark as b
from pathlib import Path
import argparse,csv,hashlib,json,random,time,sys
import numpy as np

HERE=Path(__file__).resolve().parent
MODES={'cpu':None,'rank4096':4096,'rank8192':8192,'rank_auto':'auto'}
SIZES=(4096,4097,8192,8193,16385)
def jobs(pilot):
    items=[(n,d,k,s,i) for n in SIZES
        for d,k in ([(32,16)] if pilot else [(32,16),(96,32),(128,64)])
        for s in range(964001,964002 if pilot else 964006)
        for i in ('random','kmeans++')]
    random.Random(472219).shuffle(items)
    return items

def key(job):
    return '_'.join(map(str,job))

def setup(job):
    n,d,k,seed,init=job
    X,V,T,_=b.old._gauss(n,d,k,'standard',seed)
    C=b.shared_centers(X,k,seed,init).astype(np.float32)
    return (X,V,T),C,dict(job=key(job),n=n,d=d,k=k,seed=seed,init=init,
        train_sha=b.ds.sha_data(X),val_sha=b.ds.sha_data(V),test_sha=b.ds.sha_data(T),init_sha=b.hash_centers(C))

def fingerprint(c,ev):
    log=[(x['stage'],int(x['sweep']),int(x['heat']),int(x['moved']),b.hash_centers(x['centers'])) for x in ev]
    return dict(final_sha=b.hash_centers(c),trace_sha=hashlib.sha256(json.dumps(log).encode()).hexdigest())

def one(job,index,modes):
    data,C,meta=setup(job)
    for rank in modes.values():
        b.fixed(data[0],C,job[3],rank,1)
    order=list(modes)
    random.Random(9100+index).shuffle(order)
    rows=[]
    for rep in range(4):
        for pos,name in enumerate(order):
            rank=modes[name]
            dt,c,events=b.fixed(data[0],C,job[3],rank,20)
            row=dict(**meta,method=name,rep=rep,position=pos,wall_ms=dt,
                     **fingerprint(c,events),**b.scores(data,c),**b.profile(rank))
            if not np.isfinite([dt,row['train'],row['val'],row['test']]).all() or dt<=0:
                raise RuntimeError('Invalid result')
            rows.append(row)
        order=order[1:]+order[:1]
    return rows

def evaluate(out,items):
    import pandas as pd
    a=pd.read_csv(out/'timing.csv',float_precision='round_trip')
    assert set(a.job)==set(map(key,items)) and len(a)==16*len(items)
    assert not a.duplicated(['job','method','rep']).any()
    assert set(a.method)==set(MODES) and set(a.rep)==set(range(4))
    assert a.groupby(['job','method']).position.nunique().eq(4).all()
    g=a[a.method!='cpu']
    assert (g.calls==66).all() and (g.gemms>=g.completed_blocks).all()
    assert (g.estimated_vram_bytes<=g.vram_budget_bytes).all()
    clean=g[g.oom_retries==0]
    assert (clean.gemms==66*np.ceil(clean.n/clean.block_rows)).all()
    fields=['train_sha','val_sha','test_sha','init_sha','final_sha','trace_sha','train','val','test']
    assert a[fields].notna().all().all()
    u=a.groupby('job')[fields].nunique()
    bad=u[u.max(axis=1)>1]
    bad.to_csv(out/'mismatches.csv')
    ref=pd.read_csv(HERE/'cpu_reference.csv')
    m=a[a.method=='cpu'].merge(ref,on=['job']+fields[:6],validate='many_to_one')
    keys=['n','d','k','seed','init']
    W=a.pivot(index=keys+['rep'],columns='method',values='wall_ms')
    for method in ('cpu','rank4096','rank8192'):
        W[method+'_over_auto']=W[method]/W.rank_auto
    P=W.groupby(level=keys).median()
    P.to_csv(out/'paired.csv')
    P.groupby(level=keys[:3]).median().to_csv(out/'shapes.csv')
    g.groupby(['n','d','k','method']).agg(dict(block_rows='min',gemms='median',
        candidate_ms='median',oom_retries='sum',estimated_vram_bytes='max')).to_csv(out/'profile.csv')
    b.atomic(out/'audit.json',dict(groups=len(items),runs=len(a),gpu_runs=len(g),
        within_host_mismatch_groups=len(bad),local_cpu_mismatch_groups=len(items)-m.job.nunique(),
        retry_runs=int((g.oom_retries>0).sum()),auto_single_block_runs=int(((g.method=='rank_auto')&(g.gemms==66)).sum())))

def main():
    import cupy as cp
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    if b.version!='0.4.2':raise RuntimeError('Install rda-means 0.4.2')
    gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name']
    if isinstance(gpu,bytes):gpu=gpu.decode()
    modes={k:None if v is None else b.DenseCandidates('dense_rank',block_rows=v) for k,v in MODES.items()}
    items=jobs(args.pilot)
    cfg=dict(version=b.version,pilot=args.pilot,gpu=gpu,python=sys.version.split()[0],numpy=np.__version__,
             cupy=cp.__version__,sklearn=b.sklearn.__version__,numba=b.numba.__version__,
             runtime=cp.cuda.runtime.runtimeGetVersion(),driver=cp.cuda.runtime.driverGetVersion(),
             threads=1,methods=MODES,reps=4,reheats=20,groups=len(items),
             files={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in
                    ['auto_blocks.py','dense_benchmark.py','cpu_reference.csv']})
    con=out/'contract.json'
    if con.exists() and json.loads(con.read_text())!=cfg:raise RuntimeError('Configuration changed. Use a new run ID.')
    b.atomic(con,cfg)
    start=time.time();rows=[]
    with b.execution_context(1):
        b.audit(modes)
        for i,v in enumerate(items):
            path=out/(key(v)+'.json')
            if path.exists():block=json.loads(path.read_text())
            else:
                block=one(v,i,modes);b.atomic(path,block)
            assert len(block)==16 and all(x['job']==key(v) for x in block)
            rows.extend(block)
            b.atomic(out/'status.json',dict(completed=i+1,expected=len(items),last=key(v),complete=i+1==len(items)))
            if (i+1)%10==0 or i==0 or i+1==len(items):
                b.write_csv(out/'timing.csv',rows)
                print(f'{i+1}/{len(items)} {time.time()-start:.1f}s {key(v)}',flush=True)
    evaluate(out,items)

if __name__=='__main__':main()
