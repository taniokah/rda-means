"""Isolated RDA v158 Hartigan CPU thread-count benchmark worker.
Sets RDA_THREADS and native library thread limits BEFORE importing numerical libs.
"""
import os,sys,json,hashlib,time,platform,argparse
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--threads',type=int,required=True)
    ap.add_argument('--mode',choices=['smoke','pilot','confirm','scale'],default='smoke')
    ap.add_argument('--max-budget',type=float,default=2000.)
    ap.add_argument('--root',required=True)
    ap.add_argument('--dataset',action='append',default=[])
    ap.add_argument('--seed',type=int,action='append',default=[])
    ap.add_argument('--allow-missing-official',action='store_true')
    a=ap.parse_args()
    if a.threads not in (1,2,4,8):raise ValueError('threads must be 1,2,4,8')
    os.environ['RDA_THREADS']=str(a.threads)
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[k]=str(a.threads)
    import numpy as np
    import numba
    from threadpoolctl import threadpool_limits,threadpool_info
    import rda_hartigan_runner_v158 as runner
    import rda_matched_init_v157 as v157
    import rda_hartigan_v158 as hart
    try:
        cpus=len(os.sched_getaffinity(0))
    except AttributeError:
        cpus=os.cpu_count()
    try:
        import faiss
        faiss.omp_set_num_threads(a.threads)
        faiss_threads=faiss.omp_get_max_threads()
    except ImportError:
        faiss_threads=None
    numba_threads=numba.get_num_threads()
    with threadpool_limits(limits=a.threads):
        limits=threadpool_info()
    details=dict(requested_threads=a.threads,affinity_cpus=cpus,logical_cpus=os.cpu_count(),faiss_omp_threads=faiss_threads,
                 numba_threads=numba_threads,blas_libraries=limits,
                 input_mode=a.mode,seed_list=a.seed,dataset_list=a.dataset,max_budget_ms=a.max_budget,
                 python=sys.version,numpy_version=np.__version__,platform=platform.platform())
    if any(t.get('num_threads',a.threads)!=a.threads for t in limits):
        print('WARNING: BLAS/OpenMP settings mismatch requested threads',flush=True)
    if cpus and a.threads>cpus:
        print(f'WARNING: {a.threads} threads over-subscribes {cpus} available logical CPU(s)',flush=True)
    out=Path(a.root).expanduser()/f'threads_{a.threads}'
    out.mkdir(parents=True,exist_ok=True)
    (out/'runtime_threads.json').write_text(json.dumps(details,ensure_ascii=False,indent=2))
    with threadpool_limits(limits=a.threads):
        runner.run(a.mode,root=out,datasets=a.dataset or None,seeds=a.seed or None,
                   max_budget_ms=a.max_budget,strict_official=not a.allow_missing_official)
    print('DONE',a.threads,out,flush=True)
if __name__=='__main__':main()
