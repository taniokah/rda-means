"""RDA v160 Series B: matched initial partition (IBM/RDA) and means (all).

Derived from the user-supplied v158 and the verified IBM v3 worker.
- v158 originals are read-only; the sparse fork accepts one new external-label mode.
- R/IBM fit times are measured INSIDE their respective worker processes, without
  interpreter launch, file transport or process initialization. These overheads
  are reported separately.
- The common initializer's cost is added once per independent method's elapsed
  model_time_ms; it is also published separately in each result row.
- R/official library internal initial assignments may be different although C0
  is the same. RDA/IBM initial labels are identical by construction.
"""
from __future__ import annotations
import os, sys, json, hashlib, time, traceback, subprocess, platform
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits,threadpool_info
import rda_matched_init_v157 as old
import rda_v160_sparse_external as csr_external
import cbi_random_init_v150 as dense_adapter
import v148_full64 as dense_engine

COMMON_INIT_SCHEME='v157_seed_to_repaired_partition_to_exact_means'
STAGES={
 'smoke':( ('digits_k16','csr_n4000_d512_k16_p01'), (960001,)),
 'pilot':( tuple(old.rda_datasets.PILOT), tuple(range(960101,960104))),
 'confirm':(tuple(old.rda_datasets.PILOT), tuple(range(960501,960531))),
 'scale':(tuple(old.rda_datasets.SCALE), tuple(range(960901,960904)))
}
EXTERNAL=('R-Hartigan-Wong','IBM-Hartigan')
THREAD_VARS=('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
             'BLIS_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS',
             'NUMEXPR_NUM_THREADS')

def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def nearest_labels(X,C,block=2048):
    C=np.asarray(C,dtype=np.float64)
    cn=np.einsum('ij,ij->i',C,C)
    out=np.empty(X.shape[0],dtype=np.int32)
    for lo in range(0,X.shape[0],block):
        batch=X[lo:lo+block]
        if sparse.issparse(batch):
            norms=np.asarray(batch.multiply(batch).sum(axis=1)).ravel()
            D=norms[:,None]+cn[None,:]-2*np.asarray(batch@C.T)
        else:D=cdist(batch,C,'sqeuclidean')
        out[lo:lo+batch.shape[0]]=D.argmin(axis=1).astype(np.int32)
    return out

def mean_centers(X,L,k):
    L=np.asarray(L,dtype=np.int32)
    counts=np.bincount(L,minlength=k)
    if np.any(counts==0):raise ValueError('empty initial partition')
    if sparse.issparse(X):
        A=sparse.csr_matrix((np.ones(len(L),dtype=np.float64),
               (L,np.arange(len(L)))),shape=(k,len(L)))
        sums=A@X
        if sparse.issparse(sums):sums=sums.toarray()
    else:
        sums=np.zeros((k,X.shape[1]),dtype=np.float64)
        np.add.at(sums,L,np.asarray(X,dtype=np.float64))
    return np.ascontiguousarray(np.asarray(sums,dtype=np.float64)/counts[:,None]),counts

def common_initialization(X,k,seed,kind):
    start=time.perf_counter()
    Cseed=old.shared_centers(X,k,seed,kind)  # v157 EXACT seed initializer
    L=nearest_labels(X,Cseed)
    counts=np.bincount(L,minlength=k)
    repair=[]
    # v3 deterministic donor repair: select the last sample in an overfull cluster.
    for empty in np.flatnonzero(counts==0):
        candidates=np.flatnonzero(counts[L]>1)
        if not len(candidates):raise RuntimeError('Cannot repair initial empty cluster')
        i=int(candidates[-1]);old_label=int(L[i])
        L[i]=int(empty);counts[old_label]-=1;counts[empty]+=1
        repair.append([i,old_label,int(empty)])
    Ceff,counts=mean_centers(X,L,k)
    if not np.all(np.isfinite(Ceff)):raise ValueError('Nonfinite effective centers')
    init_ms=(time.perf_counter()-start)*1000
    return dict(Cseed=Cseed,labels=L,C0=Ceff,counts=counts,
        common_init_ms=init_ms,seed_sha=digest(Cseed),center_sha=digest(Ceff),
        label_sha=digest(L),repairs=repair,
        label_changes_when_reassigned=int(np.count_nonzero(nearest_labels(X,Ceff)!=L)))

@contextmanager
def forced_dense_initial_partition(labels):
    """Only replace v148 initial state; keep v148 refinement kernel unchanged."""
    original=dense_adapter.prep_one
    labels=np.ascontiguousarray(labels,dtype=np.int32)
    def forced(X0,centers,seeds,mode,initial_precision='f32'):
        if mode!='random_single':raise RuntimeError('Unexpected dense initial mode')
        X=np.ascontiguousarray(X0,dtype=np.float64)
        X32=np.ascontiguousarray(X0,dtype=np.float32)
        k=len(centers[0])
        if X.shape[0]!=len(labels) or np.any(np.bincount(labels,minlength=k)==0):
            raise AssertionError('RDA initial partition does not match IBM')
        S,N,XX=dense_engine.fused_stats(X,labels.copy(),k)
        Q=np.einsum('ij,ij->i',S,S)
        return (X,X32,XX,labels.copy(),S,N,Q,np.arange(len(labels),dtype=np.int32)),0,[float(XX.sum()-np.sum(Q/N))]
    dense_adapter.prep_one=forced
    try:yield
    finally:dense_adapter.prep_one=original


def fit_rda_series_b(X,k,seed,prep,budgets):
    """Use unchanged RDA greedy/anneal kernels, with v160 input state only."""
    L=np.array(prep['labels'],dtype=np.int32,order='C',copy=True)
    original_init_label_hash=prep['label_sha']
    if digest(prep['labels'])!=original_init_label_hash:
        raise RuntimeError('Shared initial labels corrupted BEFORE RDA fit')
    common_ms=float(prep['common_init_ms'])
    good_budgets=tuple(float(b)-common_ms for b in budgets if float(b)>common_ms)
    out={float(b):dict(ready=False,time_ms=np.nan,centers=None,stage='INIT_TOO_LATE') for b in budgets}
    if not good_budgets:return out
    if sparse.issparse(X):
        # Only the fork supports externally supplied initial labels. All SSE and
        # annealing operations after initialization are identical to v154/v158.
        snaps,diag=csr_external.sparse_fit_path(X,k,seed,budgets=good_budgets,
            start_kind='external_partition',external_labels=L,anneal=True)
    else:
        with forced_dense_initial_partition(L):
            snaps=dense_adapter.run_cbi(
                 np.ascontiguousarray(X),[np.ascontiguousarray(prep['C0'],np.float32)],
                 [int(seed)*193],0.,budgets=good_budgets,mode='one')
    if digest(prep['labels'])!=original_init_label_hash:
        raise RuntimeError('RDA fit unexpectedly modified original shared initial labels')
    for b in budgets:
        b=float(b)
        if b<=common_ms:continue
        s=snaps[b-common_ms]
        tm=common_ms+float(s['time_ms']) if s['ready'] else np.nan
        good=bool(s['ready']) and np.isfinite(tm) and tm<=b+1e-8
        out[b]=dict(ready=good,time_ms=tm if good else np.nan,
             centers=s['centers'] if good else None,
             stage=('RDA_'+s.get('stage','')) if good else 'TIMEOUT')
    return out


def prepare_job_data(root,X,prep,kind,seed,init):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    tick=time.perf_counter()
    np.save(root/'C0.npy',prep['C0']);np.save(root/'C0_seed.npy',prep['Cseed'])
    np.save(root/'labels_init.npy',prep['labels'])
    np.asarray(prep['C0'],dtype='<f8',order='C').tofile(root/'C0.bin')
    if sparse.issparse(X):
        sparse.save_npz(root/'train.npz',X)
    else:
        np.save(root/'train.npy',X)
        np.asarray(X,dtype='<f8',order='C').tofile(root/'train.bin')
    return (time.perf_counter()-tick)*1000

def _one_external(method,X,prep,kind,seed,max_iter,work,r_script,ibm_script,ibm_python):
    job=Path(work);job.mkdir(parents=True,exist_ok=True)
    serialization_ms=prepare_job_data(job,X,prep,kind,seed,method)
    env=os.environ.copy();env.update({a:'1' for a in THREAD_VARS})
    if method=='R-Hartigan-Wong':
        if sparse.issparse(X):return dict(status='UNSUPPORTED_FORMAT',serialization_ms=serialization_ms)
        cmd=['Rscript','--vanilla',str(r_script),str(job/'train.bin'),str(X.shape[0]),
             str(X.shape[1]),str(len(prep['C0'])),str(job/'C0.bin'),str(max_iter),
             str(job/'centers.bin'),str(job/'labels.bin'),str(job/'meta.tsv')]
    else:cmd=[str(ibm_python),str(ibm_script),str(job),kind,str(seed),str(max_iter)]
    start=time.perf_counter()
    try:
        proc=subprocess.run(cmd,env=env,text=True,capture_output=True,timeout=900)
        process_ms=(time.perf_counter()-start)*1000
        (job/'stdout.log').write_text(proc.stdout)
        (job/'stderr.log').write_text(proc.stderr)
        if proc.returncode:raise RuntimeError(f'External process returned {proc.returncode}: {proc.stderr[-1200:]}')
        if method=='R-Hartigan-Wong':
            mt=dict(line.split('\t',1) for line in (job/'meta.tsv').read_text().splitlines())
            if int(mt['ifault'])==4:
                # R's documented Quick-Transfer non-convergence is a method-specific
                # invalid result, NOT a crashed subprocess. Do not score it or
                # substitute another clustering algorithm in its place.
                return dict(status='NONCONVERGED_IFAULT4',
                    error='R Hartigan-Wong Quick-Transfer non-convergence (ifault=4)',
                    ifault=4,fit_ms=float(mt['fit_seconds'])*1000.,
                    process_wall_ms=process_ms,serialization_ms=serialization_ms,
                    init_verified='R_uses_exact_supplied_centers')
            if int(mt['ifault'])!=0:raise RuntimeError('R Hartigan-Wong ifault='+mt['ifault'])
            C=np.fromfile(job/'centers.bin',dtype='<f8').reshape(prep['C0'].shape)
            labels=np.fromfile(job/'labels.bin',dtype='<i4')
            fit_ms=float(mt['fit_seconds'])*1000
            meta=dict(iterations=int(mt['iterations']),ifault=int(mt['ifault']),
                init_verified='R_uses_exact_supplied_centers',
                reported_train_sse=float(mt['train_sse_package']))
            # Independent verification that the reported assigned-SSE matches R.
            from scipy.spatial.distance import cdist
            if len(labels)!=len(X):raise AssertionError('R label count mismatch')
            assigned=float(np.square(X-C[labels]).sum())
            if not np.isclose(assigned,meta['reported_train_sse'],rtol=1e-6,atol=1e-5):
                raise RuntimeError('R package SSE mismatch with independent calculation')
        else:
            info=json.loads((job/'meta.json').read_text())
            audit=json.loads((job/'init_audit.json').read_text())
            event=[e for e in audit['events'] if e['type']=='ibm_initial_centers_verified']
            ok=(info.get('common_initial_centers_verified') is True and
                audit.get('status')=='initial_partition_and_centers_verified' and
                audit.get('expected_C0_sha256')==prep['center_sha'] and
                audit.get('expected_initial_labels_sha256')==prep['label_sha'] and
                len(event)==1 and event[0]['max_abs_center_error']<1e-8)
            if not ok:raise RuntimeError('IBM common labels/centers audit FAILED')
            C=np.load(job/'centers.npy');labels=np.load(job/'labels.npy')
            fit_ms=float(info['fit_seconds'])*1000
            meta=dict(iterations=int(info.get('iterations',-1)),
                 init_verified='IBM_same_partition_and_means',
                 center_error=float(event[0]['max_abs_center_error']))
        if C.shape!=prep['C0'].shape or not np.isfinite(C).all():
            raise RuntimeError('Invalid returned center array')
        return dict(status='COMPLETE',centers=C,labels=labels,fit_ms=fit_ms,
                    process_wall_ms=process_ms,serialization_ms=serialization_ms,**meta)
    except Exception as exc:
        return dict(status='ERROR',error=str(exc),
            process_wall_ms=(time.perf_counter()-start)*1000,
            serialization_ms=serialization_ms)

@contextmanager
def override_shared_centers(C):
    original=old.shared_centers
    fixed=np.ascontiguousarray(C,dtype=np.float64)
    old.shared_centers=lambda X,k,seed,kind:fixed.copy()
    try:yield
    finally:old.shared_centers=original


def _checkpoint(dataset,seed,kind,prep,method,budgets,method_kind='external',fit=None,init_only=False):
    rows=[]; c0=prep['C0'];hash0=prep['center_sha'];cost=prep['common_init_ms']
    for b in budgets:
        if init_only:
            # Passing the already computed shared initialization counts as a valid
            # user-supplied center set, but NOT an official fit.
            ready=cost<=b
            rows.append(dict(dataset=dataset,seed=seed,init=kind,init_sha256=hash0,
                seed_init_sha256=prep['seed_sha'],label_init_sha256=prep['label_sha'],
                method=method,iterations=0,budget_ms=b,ready=bool(ready),
                status='COMPLETE' if ready else 'TIMEOUT',
                model_time_ms=cost if ready else np.nan,
                time_ms=cost if ready else np.nan,
                common_init_ms=cost,fit_ms=0.,process_wall_ms=np.nan,
                serialization_ms=0.,stage='INIT_ONLY_NOT_OFFICIAL_FIT' if ready else 'TIMEOUT',
                init_included=True,verified=True,internal_initial_partition=('shared' if method!='R-Hartigan-Wong' else 'not_forced')))
    return rows

def evaluate(dataset,seed,budgets,include_official,max_iter,r_script,ibm_script,ibm_python,work):
    X,V,T,k=old.rda_datasets.make_data(dataset,seed)
    storage='csr' if sparse.issparse(X) else 'dense'
    # Hash original shared v158 data, as this is the same generator + seed.
    data_hash={nm:old.rda_datasets.sha_data(obj) for nm,obj in [('train',X),('val',V),('test',T)]}
    libs,_=old.available_libraries(strict=True) if include_official else ({},{})
    results=[]; audits=[]
    for kind in old.INITS:
        prep=common_initialization(X,k,seed,kind)
        ident=(f'{dataset}/{seed}/{kind}')
        audits.append(dict(dataset=dataset,seed=seed,init=kind,kind=storage,k=k,
             n_train=X.shape[0],d=X.shape[1],common_init_ms=prep['common_init_ms'],
             seed_C0_sha256=prep['seed_sha'],C0_effective_sha256=prep['center_sha'],
             labels_sha256=prep['label_sha'],repair_events=prep['repairs'],
             postmean_nearest_label_changes=prep['label_changes_when_reassigned'],
             R_initial_labels_forced=False,RDA_IBM_initial_labels_forced=True,
             RDA_dense_seed_input_is_float32=True))
        init_mses=old._score_all(X,V,T,prep['C0'])
        names=['RDA','IBM-Hartigan']+(['R-Hartigan-Wong'] if storage=='dense' else [])
        for method in names:
            for row in _checkpoint(dataset,seed,kind,prep,method,budgets,init_only=True):
                if row['ready']:row.update(train=init_mses[0],val=init_mses[1],test=init_mses[2])
                else:row.update(train=np.nan,val=np.nan,test=np.nan)
                results.append(row)
        # RDA is a single anytime training trajectory. Results are true completed
        # states at each deadline, not a post-hoc converged model assigned earlier.
        snaps=fit_rda_series_b(X,k,seed,prep,budgets)
        for b in budgets:
            s=snaps[float(b)];ok=bool(s['ready'])
            values=old._score_all(X,V,T,s['centers'] if ok else None)
            results.append(dict(dataset=dataset,seed=seed,init=kind,
                init_sha256=prep['center_sha'],seed_init_sha256=prep['seed_sha'],
                label_init_sha256=prep['label_sha'],method='RDA',iterations=-1,
                budget_ms=b,status='COMPLETE' if ok else 'TIMEOUT',ready=ok,
                model_time_ms=s['time_ms'] if ok else np.nan,
                time_ms=s['time_ms'] if ok else np.nan,
                common_init_ms=prep['common_init_ms'],fit_ms=(s['time_ms']-prep['common_init_ms']) if ok else np.nan,
                process_wall_ms=np.nan,serialization_ms=0.,stage=s['stage'] if ok else 'TIMEOUT',
                train=values[0],val=values[1],test=values[2],
                init_included=True,verified=True,internal_initial_partition='shared'))
        # Independent pre-worker audit: never pass mutated initial labels to IBM.
        if digest(prep['labels'])!=prep['label_sha']:
            raise RuntimeError(f'Initial labels mutated before IBM: {ident}')
        recomputed,_=mean_centers(X,prep['labels'],k)
        if not np.allclose(recomputed,prep['C0'],rtol=1e-12,atol=1e-12):
            raise RuntimeError(f'Initial labels and centers mismatch before IBM: {ident}')
        for method in EXTERNAL:
            if storage=='csr' and method=='R-Hartigan-Wong':continue
            job=Path(work)/dataset/str(seed)/kind/method
            result=_one_external(method,X,prep,storage,seed,max_iter,job,r_script,ibm_script,ibm_python)
            # Always publish compact worker verification evidence in the export,
            # without requiring the temporary child-process directory.
            record=dict(method=method,status=result['status'],
                        fit_ms=result.get('fit_ms'),process_wall_ms=result.get('process_wall_ms'),
                        initialization_verified=result.get('init_verified'),
                        center_error=result.get('center_error'),
                        iterations=result.get('iterations'),ifault=result.get('ifault'),
                        error=result.get('error'))
            if (job/'init_audit.json').exists():
                audit_doc=json.loads((job/'init_audit.json').read_text())
                record['IBM_init_audit']=audit_doc
            elif (job/'meta.tsv').exists():
                record['R_fit_meta']=(job/'meta.tsv').read_text()
            audits[-1].setdefault('external_runs',[]).append(record)
            if result['status']=='ERROR':
                audits[-1].setdefault('errors',[]).append(dict(method=method,message=result.get('error','')))
            if result['status']=='COMPLETE':
                C=result['centers'];vals=old._score_all(X,V,T,C)
                core=float(result['fit_ms']);total=float(prep['common_init_ms'])+core
            else:
                vals=(np.nan,)*3;core=np.nan;total=np.nan
            for b in budgets:
                ok=result['status']=='COMPLETE' and total<=b
                status=('COMPLETE' if ok else 'TIMEOUT') if result['status']=='COMPLETE' else result['status']
                results.append(dict(dataset=dataset,seed=seed,init=kind,
                    init_sha256=prep['center_sha'],seed_init_sha256=prep['seed_sha'],
                    label_init_sha256=prep['label_sha'],method=method,iterations=max_iter,
                    budget_ms=b,status=status,ready=bool(ok),
                    model_time_ms=total if ok else np.nan,
                    time_ms=total if ok else np.nan,common_init_ms=prep['common_init_ms'],
                    fit_ms=core,process_wall_ms=result.get('process_wall_ms',np.nan),
                    serialization_ms=result.get('serialization_ms',np.nan),
                    stage='OFFICIAL_FIT' if ok else status,
                    train=vals[0] if ok else np.nan,val=vals[1] if ok else np.nan,
                    test=vals[2] if ok else np.nan,
                    init_included=True,
                    verified=result['status']=='COMPLETE',
                    init_verified=result.get('init_verified',''),
                    actual_iterations=result.get('iterations',np.nan),
                    ifault=result.get('ifault',np.nan),
                    center_error=result.get('center_error',np.nan),
                    internal_initial_partition=('same' if method=='IBM-Hartigan' else 'not_forced'),
                    error=result.get('error','')))
        if include_official:
            for fam,iters in old.BASELINES:
                with override_shared_centers(prep['C0']):
                    C,dt,status,used_hash=old.fit_baseline(X,k,seed,kind,fam,iters,libs)
                if status=='COMPLETE' and used_hash!=prep['center_sha']:
                    raise AssertionError('Official baseline initial center hash mismatch: '+str(fam))
                vals=old._score_all(X,V,T,C) if status=='COMPLETE' else [np.nan]*3
                total=prep['common_init_ms']+dt if status=='COMPLETE' else np.nan
                for b in budgets:
                    ok=status=='COMPLETE' and total<=b
                    st=('COMPLETE' if ok else 'TIMEOUT') if status=='COMPLETE' else status
                    results.append(dict(dataset=dataset,seed=seed,init=kind,
                         init_sha256=prep['center_sha'],seed_init_sha256=prep['seed_sha'],
                         label_init_sha256=prep['label_sha'],method=fam,iterations=iters,
                         budget_ms=b,status=st,ready=bool(ok),
                         model_time_ms=total if ok else np.nan,
                         time_ms=total if ok else np.nan,common_init_ms=prep['common_init_ms'],
                         fit_ms=dt,process_wall_ms=np.nan,serialization_ms=0.,
                         stage=f'OFFICIAL_FIT_ITER_{iters}' if ok else st,
                         train=vals[0] if ok else np.nan,val=vals[1] if ok else np.nan,
                         test=vals[2] if ok else np.nan,init_included=True,
                         verified=(status=='COMPLETE'),internal_initial_partition='not_forced'))
    frame=pd.DataFrame(results)
    assert not frame.duplicated(['dataset','seed','init','method','iterations','budget_ms']).any()
    assert frame.loc[~frame.ready,['train','val','test']].isna().all().all()
    assert (frame.loc[frame.ready,'time_ms']<=frame.loc[frame.ready,'budget_ms']+1e-8).all()
    assert (frame.groupby(['dataset','seed','init']).init_sha256.nunique()==1).all()
    # Initial-only rows are strictly identified and must not be mistaken as fit.
    return frame,dict(dataset=dataset,seed=int(seed),storage=storage,data_sha256=data_hash,
                      init_audits=audits,k=k,n=X.shape[0],d=X.shape[1],
                      metric='nearest centroid SSE / N; fixed centers on validation and test',
                      timing='model_time_ms = common initial computation + worker internal fit; excludes worker process and file IO')


def best_by_train(df):
    # Exclude init-only from main analysis, and select based on Train only.
    good=df[(df.status=='COMPLETE')&(df.ready)&(df.iterations!=0)].copy()
    if good.empty:return good
    keys=['dataset','seed','init','budget_ms','method']
    return good.sort_values(['train','model_time_ms','iterations'],kind='stable').drop_duplicates(keys)

def compare(df):
    best=best_by_train(df)
    rows=[]
    for (ds,seed,kind,b),g in df.groupby(['dataset','seed','init','budget_ms']):
        z=best[(best.dataset==ds)&(best.seed==seed)&(best.init==kind)&(best.budget_ms==b)]
        r=z[z.method=='RDA']
        for method in sorted(set(df.method)-{'RDA'}):
            if not (g.method==method).any():continue
            q=z[z.method==method]
            if not len(r) or not len(q):outcome='NO_COMPARABLE_COMPLETION'
            else:
                a=r.iloc[0];c=q.iloc[0]
                outcome='RDA_TRAIN_MSE_LOWER' if a.train<c.train else 'BASELINE_TRAIN_MSE_LOWER_OR_EQUAL'
            rows.append(dict(dataset=ds,seed=seed,init=kind,budget_ms=b,baseline=method,
                outcome=outcome,rda_test=r.iloc[0].test if len(r) else np.nan,
                baseline_test=q.iloc[0].test if len(q) else np.nan,
                rda_time_ms=r.iloc[0].model_time_ms if len(r) else np.nan,
                baseline_time_ms=q.iloc[0].model_time_ms if len(q) else np.nan))
    return pd.DataFrame(rows)


def run(mode='smoke',root='/content/RDA_Journal_v160_ExternalHartigan',datasets=None,
        seeds=None,max_budget_ms=2000.,include_official=False,max_iter=100,
        r_script=None,ibm_script=None,ibm_python=None):
    if mode not in STAGES:raise ValueError(mode)
    default_d,default_s=STAGES[mode]
    datasets=tuple(datasets or default_d);seeds=tuple(seeds or default_s)
    if not set(datasets).issubset(set(old.rda_datasets.ALL)):
        raise ValueError('Unknown dataset name')
    budgets=tuple(float(b) for b in old.BUDGETS if b<=max_budget_ms)
    if not budgets:raise ValueError('No positive budget')
    root=Path(root);sub=root/mode;sub.mkdir(parents=True,exist_ok=True)
    r_script=Path(r_script);ibm_script=Path(ibm_script)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),Path(csr_external.__file__),r_script,ibm_script)}
    spec=dict(version='v160-fix2',mode=mode,datasets=datasets,seeds=seeds,budgets=budgets,
         inits=old.INITS,threads=1,include_official=bool(include_official),max_iter=int(max_iter),
         source_sha256=hashes,scheme=COMMON_INIT_SCHEME,series='B',
         score_protocol='train_only_model_selection_test_fixed_centers',
         timing='common_init + fit_only (process and data-file I/O outside)',
         r_initial_labels_forced=False,ibm_rda_initial_labels_forced=True,
         RDA_sparse_external_partition_fork=True,
         IBM_python_executable=str(ibm_python),
         environment=dict(python=sys.version, numpy=np.__version__,platform=platform.platform()))
    p=sub/'spec.json'
    if p.exists() and json.loads(p.read_text())!=json.loads(json.dumps(spec)):
        raise RuntimeError('Incompatible experiment specification: use a NEW results root')
    p.write_text(json.dumps(spec,indent=2,ensure_ascii=False))
    print('Prewarm RDA Numba kernels outside training timer',flush=True)
    with threadpool_limits(limits=1):
        assert csr_external.validate_exact_sparse()
        csr_external.warmup()
        demo=np.array([[0.,0.],[1.,0.],[8.,1.],[9.,1.],[10.,1.]],dtype=float)
        pp=common_initialization(demo,2,960000,'random')
        s=fit_rda_series_b(demo,2,960000,pp,(300.,))
        assert 300. in s
        for ds in datasets:
            for seed in seeds:
                p=sub/'raw'/ds/f'{seed}.csv';q=p.with_suffix('.json')
                if p.exists() and q.exists():
                    previous=pd.read_csv(p)
                    failed=previous[(previous.method.isin(EXTERNAL)) &
                                    (previous.iterations!=0) &
                                    (previous.status=='ERROR')]
                    if not failed.empty:
                        raise RuntimeError(f'Previous external error in {p}; review audit and reset the failed job before resuming')
                    print('SKIP',ds,seed,flush=True);continue
                print('RUN',ds,seed,flush=True)
                try:
                    df,meta=evaluate(ds,seed,budgets,include_official,max_iter,
                       r_script,ibm_script,ibm_python,
                       work=Path('/content/RDA_Journal_v160_temp'))
                    p.parent.mkdir(parents=True,exist_ok=True)
                    tmp=p.with_suffix('.csv.tmp');df.to_csv(tmp,index=False);tmp.replace(p)
                    meta['spec_sha256']=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
                    tmp=q.with_suffix('.json.tmp');tmp.write_text(json.dumps(meta,indent=2));tmp.replace(q)
                    nerrors=int((df.status=='ERROR').sum())
                    if nerrors:
                        print('FAIL-FAST external worker errors:',ds,seed,nerrors,flush=True)
                        raise RuntimeError(f'External Hartigan failed in {ds}/{seed}. Inspect per-seed JSON and worker logs before resuming.')
                except Exception:
                    (sub/'errors').mkdir(exist_ok=True,parents=True)
                    (sub/'errors'/f'{ds}_{seed}.txt').write_text(traceback.format_exc())
                    raise
    files=sorted((sub/'raw').rglob('*.csv'))
    if files:
        df=pd.concat((pd.read_csv(f) for f in files),ignore_index=True)
        df.to_csv(sub/'all_results.csv',index=False)
        best_by_train(df).to_csv(sub/'train_only_best.csv',index=False)
        compare(df).to_csv(sub/'pairwise_comparison.csv',index=False)
        summary=df[df.iterations!=0].groupby(['method','init','budget_ms','status'],dropna=False).agg(
           count=('status','size'),completed=('ready','sum'),mean_test=('test','mean'),
           mean_model_time_ms=('model_time_ms','mean')).reset_index()
        summary.to_csv(sub/'summary.csv',index=False)
    print('COMPLETED',len(files),'/',len(datasets)*len(seeds),flush=True)
    return sub
