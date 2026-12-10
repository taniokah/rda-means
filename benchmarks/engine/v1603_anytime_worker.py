"""Independent deadline checkpoints comparing original vs parallel-patched v159 CSR RDA.
EXPERIMENTAL; does not substitute v160.2 code or its official baseline benchmarks.
"""
import argparse,os,sys,json,time,hashlib,platform
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--threads',type=int,required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--mode',choices=['smoke','pilot'],default='smoke')
    args=ap.parse_args()
    for env in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
        os.environ[env]=str(args.threads)
    import numpy as np,pandas as pd,numba
    from scipy import sparse
    from threadpoolctl import threadpool_limits
    import rda_v154_init_shared as rda
    from rda_v1603_parallel import ParallelPatch
    from rda_sparse import score
    numba.set_num_threads(args.threads)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=args.threads):
        rda.warmup()
        # Also pre-compile parallel paths outside the budget timing
        patch=ParallelPatch(rda,args.threads)
        X0=sparse.random(300,96,density=.08,format='csr',random_state=42,dtype=np.float64)
        X0.sort_indices();X0.sum_duplicates()
        patch.activate()
        try:rda.sparse_fit_path(X0,8,42,budgets=(200.,),greedy_epochs=1,max_reheats=1)
        finally:patch.deactivate()
        records=[]
        ds=[('csr_signed_4k',4000,512,16,.025)]
        if args.mode=='pilot':ds.append(('csr_signed_10k',10000,512,32,.025))
        budgets=(5.,50.,500.) if args.mode=='smoke' else (5.,50.,500.,1000.,2000.,10000.)
        seeds=[960001] if args.mode=='smoke' else [960101,960102,960103]
        for name,n,d,k,density in ds:
            for seed in seeds:
                rng=np.random.default_rng(seed)
                nnz=max(1,round(d*density))
                indptr=np.arange(n+1,dtype=np.int32)*nnz
                inds=np.empty(n*nnz,dtype=np.int32)
                vals=np.empty(n*nnz,dtype=np.float64)
                for i in range(n):
                    s=slice(i*nnz,(i+1)*nnz)
                    inds[s]=np.sort(rng.choice(d,nnz,replace=False))
                    vals[s]=rng.standard_normal(nnz)
                X=sparse.csr_matrix((vals,inds,indptr),shape=(n,d))
                # Train only. Validation/test are generated but not supplied to the algorithm.
                tv=np.random.default_rng(seed+100000)
                V=sparse.random(max(150,n//5),d,density=density,format='csr',random_state=tv.integers(1,100000),dtype=np.float64)
                T=sparse.random(max(150,n//5),d,density=density,format='csr',random_state=tv.integers(1,100000),dtype=np.float64)
                for kind in ('random_points','kmeans++'):
                    for method in ('sequential','parallel_index_prefetch'):
                        patch.reset()
                        if method=='parallel_index_prefetch':patch.activate()
                        try:
                            states,diag=rda.sparse_fit_path(X,k,seed,budgets=budgets,start_kind=kind,anneal=True)
                        finally:
                            patch.deactivate()
                        metadata=patch.report() if method!='sequential' else {}
                        for b in budgets:
                            s=states[b]
                            C=s['centers']
                            row=dict(method=method,threads=args.threads,dataset=name,seed=seed,init=kind,
                                budget_ms=b,ready=bool(s['ready']),time_ms=float(s['time_ms']),
                                stage=s['stage'],train_mse=float(score(X,C)) if C is not None else float('nan'),
                                val_mse=float(score(V,C)) if C is not None else float('nan'),
                                test_mse=float(score(T,C)) if C is not None else float('nan'),
                                data_sha256=hashlib.sha256(X.indptr.tobytes()+X.indices.tobytes()+X.data.tobytes()).hexdigest(),
                                parallel_index_calls=metadata.get('parallel_index_calls',0),
                                parallel_batch_calls=metadata.get('parallel_batch_calls',0),
                                parallel_candidate_rows=metadata.get('parallel_candidate_rows',0),
                                prefetched_skipped_rows=metadata.get('prefetch_skipped_rows',0),
                                index_workers=json.dumps(metadata.get('index_unique_worker_ids',[])),
                                candidate_workers=json.dumps(metadata.get('candidate_unique_worker_ids',[])))
                            records.append(row)
                        print(args.threads,name,seed,kind,method,'final stage',states[budgets[-1]]['stage'],
                              'index_calls',metadata.get('parallel_index_calls',0),
                              'batch_calls',metadata.get('parallel_batch_calls',0),flush=True)
                        if method=='parallel_index_prefetch':
                            assert metadata['parallel_index_calls']>0 and metadata['parallel_batch_calls']>0
                            if args.threads>1:
                                assert len(metadata['index_unique_worker_ids'])>1 and len(metadata['candidate_unique_worker_ids'])>1
    pd.DataFrame(records).to_csv(out/'anytime_checkpoint_results.csv',index=False)
    (out/'SUCCESS').write_text('v160.3 anytime demo completed; not journal confirm\n')
    print('SUCCESS',out)
if __name__=='__main__':main()
