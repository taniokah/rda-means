"""Launch fresh Python processes per CPU thread setting; no reuse of imported Numba/BLAS state."""
import os,sys,subprocess,json,argparse,shutil
from pathlib import Path

def launch(mode='smoke',threads=(1,2,4,8),root='results_v159',max_budget_ms=None,
           datasets=(),seeds=(),require_official=True,stop_on_error=True):
    src=Path(__file__).resolve().parent
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    budget=float(max_budget_ms if max_budget_ms is not None else (2000. if mode=='smoke' else 60000.))
    for p in threads:
        p=int(p)
        if p not in (1,2,4,8):raise ValueError(p)
        cmd=[sys.executable,str(src/'rda_v159_worker.py'),'--threads',str(p),'--mode',mode,
             '--root',str(root),'--max-budget',str(budget)]
        for d in datasets:cmd.extend(['--dataset',d])
        for s in seeds:cmd.extend(['--seed',str(s)])
        if not require_official:cmd.append('--allow-missing-official')
        print('EXEC', ' '.join(cmd),flush=True)
        env=os.environ.copy();env['PYTHONPATH']=str(src)+os.pathsep+env.get('PYTHONPATH','')
        env['RDA_THREADS']=str(p)
        for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
            env[name]=str(p)
        # no child process of the same thread setting runs concurrently
        proc=subprocess.run(cmd,env=env)
        if proc.returncode:
            if stop_on_error:raise RuntimeError(f'worker failed: {p} threads; returncode={proc.returncode}')
            print('FAIL',p,proc.returncode)
    from rda_v159_analysis import analyze
    return analyze(root,mode)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',default='smoke');ap.add_argument('--root',default='results_v159')
    ap.add_argument('--threads',type=int,nargs='+',default=[1,2,4,8]);ap.add_argument('--max-budget-ms',type=float,default=None)
    ap.add_argument('--dataset',action='append',default=[]);ap.add_argument('--seed',type=int,action='append',default=[])
    ap.add_argument('--allow-missing-official',action='store_true')
    a=ap.parse_args()
    launch(a.mode,a.threads,a.root,a.max_budget_ms,a.dataset,a.seed,require_official=not a.allow_missing_official)
