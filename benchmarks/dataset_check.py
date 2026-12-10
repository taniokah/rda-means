"""Dataset acquisition/preprocessing check: one process per case, no clustering.
One seed only. Full registry by default; optional subset. No input arrays exported.
"""
import os,sys,argparse,json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
THREAD_VARS=('RDA_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')

def child(name,seed,out):
    sys.path.insert(0,str(ROOT/'engine'))
    from benchmark_inputs import data
    from gpu_p2_fix4_runtime import atomic_json
    import rda_datasets as ds
    import numpy as np
    from scipy import sparse
    from threadpoolctl import threadpool_limits
    start=time.monotonic()
    with threadpool_limits(limits=1):
        X,V,T,k=data(name,seed)
        result=dict(dataset=name,seed=seed,status='PASS',k=int(k),splits={})
        for n,z in [('train',X),('val',V),('test',T)]:
            vals=z.data if sparse.issparse(z) else z
            assert z.ndim==2 and z.shape[0]>0 and z.shape[1]==X.shape[1] and np.isfinite(vals).all()
            if sparse.issparse(z):assert sparse.isspmatrix_csr(z)
            result['splits'][n]=dict(shape=list(z.shape),dtype=str(z.dtype),format='csr' if sparse.issparse(z) else 'dense',sha256=ds.sha_data(z),canonical_csr=bool(z.has_canonical_format) if sparse.issparse(z) else None)
        assert 2<=k<=X.shape[0]
    result['wall_s']=time.monotonic()-start
    atomic_json(out,result)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--cache',required=True);p.add_argument('--datasets',nargs='+');p.add_argument('--seed',type=int,default=961501);p.add_argument('--child');a=p.parse_args()
    os.environ.update({k:'1' for k in THREAD_VARS});os.environ['SCIKIT_LEARN_DATA']=str(Path(a.cache).resolve())
    if a.child:child(a.child,a.seed,Path(a.out));return
    sys.path.insert(0,str(ROOT/'engine'))
    import rda_datasets as ds
    from benchmark_inputs import EXTRA_SCALE
    from gpu_p2_fix4_runtime import atomic_json
    all_cases=list(dict.fromkeys(list(ds.PILOT)+list(ds.SCALE)+EXTRA_SCALE));cases=a.datasets or all_cases
    if not set(cases)<=set(all_cases) or len(cases)!=len(set(cases)):raise ValueError('Unknown or duplicate datasets')
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
    records=[]
    for name in cases:
        result=out/f'{name}.json';result.unlink(missing_ok=True)
        cmd=[sys.executable,'-u',__file__,'--out',str(result),'--cache',a.cache,'--seed',str(a.seed),'--child',name]
        with (out/f'{name}.log').open('w') as log:rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
        if rc==0 and result.exists():r=json.loads(result.read_text())
        else:r=dict(dataset=name,seed=a.seed,status='FAILED',exit_code=rc,log=f'{name}.log');print((out/f'{name}.log').read_text(errors='replace')[-2500:],flush=True)
        records.append(r);atomic_json(out/'dataset_check.json',dict(expected=len(cases),checked=len(records),passed=sum(x['status']=='PASS' for x in records),records=records));print(name,r['status'],flush=True)
    if not all(r['status']=='PASS' for r in records):raise SystemExit(1)
if __name__=='__main__':main()
