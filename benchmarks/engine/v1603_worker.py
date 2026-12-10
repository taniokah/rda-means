"""Colab CPU isolated worker for v160.3 parallel-path smoke and benchmark.
No dependency on official e-means/SparseKmeans because THIS is a CSR kernel smoke,
not the Journal full comparison. Outputs raw per-seed paired data.
"""
import os,sys,argparse,json,time,hashlib,platform
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--output',required=True)
    ap.add_argument('--mode',choices=['smoke','pilot'],default='smoke')
    a=ap.parse_args()
    for key in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[key]=str(a.threads)
    import numpy as np
    from scipy import sparse
    import numba
    from threadpoolctl import threadpool_limits
    from legacy_inverted import _initialize,_index_from_sums
    from index_hartigan import indexed_hartigan_epoch
    import rda_v154_init_shared as engine
    from rda_v1603_parallel import ParallelPatch,parallel_candidate_dots,parallel_index_from_sums
    numba.set_num_threads(a.threads)
    assert numba.get_num_threads()==a.threads
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    import pandas as pd

    def data_case(seed,n,d,k,density,signed=True):
        rng=np.random.default_rng(seed)
        # fixed nnz per row, sorted and no duplicate indices; reproduce across thread counts
        nnz=max(1,int(round(d*density)))
        indptr=np.arange(0,(n+1)*nnz,nnz,dtype=np.int32)
        idx=np.empty(n*nnz,dtype=np.int32);val=np.empty(n*nnz,dtype=np.float64)
        for row in range(n):
            sl=slice(row*nnz,(row+1)*nnz)
            idx[sl]=np.sort(rng.choice(d,nnz,replace=False))
            val[sl]=rng.normal(size=nnz) if signed else rng.random(nnz)
        X=sparse.csr_matrix((val,idx,indptr),shape=(n,d))
        lab=rng.integers(k,size=n,dtype=np.int32)
        for j in range(k):lab[j]=j
        labsig=hashlib.sha256(lab.tobytes()).hexdigest()
        xsig=hashlib.sha256(X.indptr.tobytes()+X.indices.tobytes()+X.data.tobytes()).hexdigest()
        return X,lab,labsig,xsig

    def snapshot(X,L,k):
        S,N,Q,_,xx=_initialize(X.indptr,X.indices,X.data,L,k,X.shape[1])
        return S,N,Q,xx

    # Warmups not included in measured elapsed. Check matching index construction.
    X0,L0,_,_=data_case(71,180,64,8,.12)
    S0,N0,Q0,xx0=snapshot(X0,L0,8)
    hp,np0,pp,tidx=parallel_index_from_sums(S0,8,64)
    h0,n0,p0=_index_from_sums(S0,8,64)
    assert np.array_equal(hp,h0) and np.array_equal(np0,n0) and np.array_equal(pp,p0)
    dummy,tid=parallel_candidate_dots(X0.indptr,X0.indices,X0.data,np.arange(180,dtype=np.int32),S0,8)

    cases=[('csr_signed_small',180,64,8,.12,71),('csr_signed_k32',400,128,32,.08,72),
           ('csr_signed_k64',500,128,64,.08,73),('csr_nonnegative',500,128,16,.09,74)]
    if a.mode=='smoke':
        cases += [('csr_4k',4000,512,16,.025,950001)]
    else:
        cases += [('csr_4k',4000,512,16,.025,950001),('csr_10k',10000,512,32,.025,950002)]
    records=[]
    patch=ParallelPatch(engine,a.threads)
    with threadpool_limits(limits=a.threads):
        for name,n,d,k,pct,seed in cases:
            X,L0,labhash,xhash=data_case(seed,n,d,k,pct,signed=not name.endswith('nonnegative'))
            rng=np.random.default_rng(seed+4)
            order=np.ascontiguousarray(rng.permutation(n),dtype=np.int32)
            # for identical semantics compare the SAME single exact Hartigan epoch
            base_lab=L0.copy();S,N,Q,xx=snapshot(X,base_lab,k)
            h,nex,prv=_index_from_sums(S,k,d)
            t0=time.perf_counter()
            base_moves=indexed_hartigan_epoch(X.indptr,X.indices,X.data,order,base_lab,S,N,Q,xx,k,h,nex,prv)
            base_time_ms=1000*(time.perf_counter()-t0)
            base_loss=float(xx.sum()-np.sum(Q/N))
            (S_base,N_base,Q_base,lab_base,head_base,nex_base,prv_base)=(S.copy(),N.copy(),Q.copy(),base_lab.copy(),h.copy(),nex.copy(),prv.copy())
            # candidate + parallel index timed incl setup
            new_lab=L0.copy();S,N,Q,xx=snapshot(X,new_lab,k)
            patch.reset()
            h,nex,prv=patch.index(S,k,d)
            t0=time.perf_counter()
            new_moves=patch.epoch(X.indptr,X.indices,X.data,order,new_lab,S,N,Q,xx,k,h,nex,prv)
            new_time_ms=1000*(time.perf_counter()-t0)
            new_loss=float(xx.sum()-np.sum(Q/N))
            # Match the ORIGINAL exact algorithm, not only MSE
            assert new_moves==base_moves,(name,base_moves,new_moves)
            assert np.array_equal(new_lab,lab_base),(name,'labels mismatch')
            assert np.array_equal(N,N_base),(name,'counts mismatch')
            assert np.allclose(S,S_base,rtol=1e-13,atol=1e-12),(name,'S mismatch')
            assert np.allclose(Q,Q_base,rtol=1e-13,atol=1e-11),(name,'Q mismatch')
            assert np.isclose(new_loss,base_loss,rtol=1e-13,atol=1e-11),(name,'SSE mismatch')
            # full index equivalence only if updated in identical order
            assert np.array_equal(h,head_base) and np.array_equal(nex,nex_base) and np.array_equal(prv,prv_base),(name,'posting structure mismatch')
            # Check actual Numba thread IDs observed inside prange, not just requested threads
            r=patch.report()
            assert r['parallel_index_calls']>0 and r['parallel_batch_calls']>0
            if a.threads>1 and n>=180:
                assert len(r['candidate_unique_worker_ids'])>1, (name,'parallel candidate kernel NOT executed across threads',r)
                assert len(r['index_unique_worker_ids'])>1, (name,'parallel index kernel NOT executed across threads',r)
            row=dict(phase='initial',case=name,n=n,d=d,k=k,nnz=X.nnz,seed=seed,threads=a.threads,
                 data_sha256=xhash,initial_labels_sha256=labhash,
                 base_moves=int(base_moves),new_moves=int(new_moves),
                 base_assigned_sse=base_loss,new_assigned_sse=new_loss,
                 baseline_epoch_ms=base_time_ms,parallel_epoch_ms=new_time_ms,
                 **{q:json.dumps(v) if isinstance(v,list) else v for q,v in r.items()},
                 equality_ok=True)
            records.append(row)
            # A deliberately near-local-optimum state tests that parallel
            # speculative scoring can ACTUALLY skip exact sequential work.
            settled=lab_base.copy()
            ss,nn,qq,xn2=snapshot(X,settled,k)
            hh,nx,pr=_index_from_sums(ss,k,d)
            converged=False
            for _ in range(35):
                nm=indexed_hartigan_epoch(X.indptr,X.indices,X.data,order,settled,
                                          ss,nn,qq,xn2,k,hh,nx,pr)
                if not nm:
                    converged=True
                    break
            # Compare the new strategy to the exact original from this SAME
            # end state, regardless of whether max sweep count was reached.
            c1=settled.copy();aS,aN,aQ,aXX=snapshot(X,c1,k)
            ah,an,ap=_index_from_sums(aS,k,d)
            t0=time.perf_counter()
            ma=indexed_hartigan_epoch(X.indptr,X.indices,X.data,order,c1,aS,aN,aQ,aXX,k,ah,an,ap)
            base_ms=(time.perf_counter()-t0)*1000.
            c2=settled.copy();bS,bN,bQ,bXX=snapshot(X,c2,k)
            patch.reset();bh,bnx,bpr=patch.index(bS,k,d)
            t0=time.perf_counter()
            mb=patch.epoch(X.indptr,X.indices,X.data,order,c2,bS,bN,bQ,bXX,k,bh,bnx,bpr)
            par_ms=(time.perf_counter()-t0)*1000.
            assert ma==mb and np.array_equal(c1,c2),(name,'settled labels')
            assert np.array_equal(aN,bN) and np.allclose(aS,bS,rtol=1e-13,atol=1e-12)
            assert np.allclose(aQ,bQ,rtol=1e-13,atol=1e-11)
            assert np.array_equal(ah,bh) and np.array_equal(an,bnx) and np.array_equal(ap,bpr)
            rr=patch.report()
            records.append(dict(phase='post_hartigan',converged_before=converged,
                 case=name,n=n,d=d,k=k,nnz=X.nnz,seed=seed,threads=a.threads,
                 data_sha256=xhash,initial_labels_sha256=labhash,
                 base_moves=int(ma),new_moves=int(mb),
                 base_assigned_sse=float(aXX.sum()-np.sum(aQ/aN)),
                 new_assigned_sse=float(bXX.sum()-np.sum(bQ/bN)),
                 baseline_epoch_ms=base_ms,parallel_epoch_ms=par_ms,
                 **{q:json.dumps(v) if isinstance(v,list) else v for q,v in rr.items()},equality_ok=True))
            print(name,'post_sweeps',converged,'moves',mb,
                  'parallel skip',rr['prefetch_skipped_rows'],'/',n,flush=True)
            print(name,'moves' ,new_moves,'baseline_ms',round(base_time_ms,3),'new_ms',round(new_time_ms,3),
                  'index_workers',r['index_unique_worker_ids'],'batch_workers',r['candidate_unique_worker_ids'],
                  'prefetch_skipped',r['prefetch_skipped_rows'],flush=True)
    pd.DataFrame(records).to_csv(out/'kernel_smoke_results.csv',index=False)
    (out/'environment.json').write_text(json.dumps(dict(numba=numba.__version__,numpy=np.__version__,
        scipy=__import__('scipy').__version__,python=sys.version,platform=platform.platform(),
        numba_threads=numba.get_num_threads(),cpu_affinity=list(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None),indent=2))
    (out/'SUCCESS').write_text('v160.3 exact parity and parallel worker execution verified\n')
    print('SUCCESS:',out,flush=True)

if __name__=='__main__':main()
