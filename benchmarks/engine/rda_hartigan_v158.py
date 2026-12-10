"""RDA v158 Hartigan ablation, extending user-supplied v157 source.

The exact SAME data/seed/init + RDA kernels are used. Hartigan-Control:
  dense = original v148 greedy 4 sweeps q4, no Metropolis/reheat;
  CSR = original v154 greedy 3 epochs all K, no Metropolis/reheat.
Hartigan-Converged:
  dense = same q4 exact SSE move repeated to convergence (max 100 epochs),
  CSR = same full-K exact SSE move repeated to convergence (max 100 epochs).
Hartigan-FullK (dense only) = all-K exact SSE relocation with same ordering.
Each run independently regenerates COMMON initial centers INSIDE the measured
window. Evaluation of MSE occurs OUTSIDE the fitting timer, as in v157.
"""
from __future__ import annotations
import time
import numpy as np
from scipy import sparse
import rda_matched_init_v157 as v157
import rda_v154_init_shared as csr_engine
import cbi_random_init_v150 as dense_adapter
import v148_full64 as dense_engine

BUDGETS=v157.BUDGETS
INITS=v157.INITS
HARTIGAN=('Hartigan-controlled','Hartigan-converged','Hartigan-fullK')


def fit_hartigan(X,k,seed,kind,budgets,variant='Hartigan-converged'):
    """Returns deadline snapshots identical in format to v157.fit_rda()."""
    budgets=tuple(sorted(map(float,budgets)))
    if variant not in HARTIGAN:raise ValueError(variant)
    if sparse.issparse(X):
        if variant=='Hartigan-fullK':return None
        sweeps=3 if variant=='Hartigan-controlled' else 100
        snaps,diag=csr_engine.sparse_fit_path(X,k,seed,budgets=budgets,
                    start_kind='random_points' if kind=='random' else 'kmeans++',
                    greedy_epochs=sweeps,anneal=False)
        return snaps
    # The *same* dense preprocessor, same greedy q4 and same exact SSE update.
    # For fullK: exact all-centroid evaluation, rather than q4 candidates.
    t0=time.perf_counter()
    C=v157.shared_centers(X,k,seed,kind)
    initial_ms=1000.*(time.perf_counter()-t0)
    allow=tuple(b-initial_ms for b in budgets if b>initial_ms)
    notready=lambda:{'ready':False,'time_ms':np.nan,'centers':None,'stage':'init_late'}
    if not allow:return {b:notready() for b in budgets}
    q=k if variant=='Hartigan-fullK' else 4
    sweeps=4 if variant=='Hartigan-controlled' else 100
    with dense_adapter.patch_one():
        events,snapshots,diag=dense_engine.fit_path(
            np.ascontiguousarray(X),
            [np.ascontiguousarray(C,np.float32),np.ascontiguousarray(C,np.float32)],
            [int(seed)*193,int(seed)*193],
            budgets=allow,init_mode='random_single',
            chunk=256,greedy_sweeps=sweeps,q_greedy=q,
            qmeta=24,qrepair=16,qrepair_first=8 if k>=64 else 16,qrepair_second=16,
            proposal_fraction=.55,long_schedule='high',ranking_policy='f64',
            max_reheats=0,patience=10000,
            initial_precision='f32',greedy_precision='f32',reheat=False)
    out={};it=iter(snapshots)
    for b in budgets:
        if b<=initial_ms:
            out[b]=notready();continue
        s=next(it)
        dt=initial_ms+float(s['time_ms']) if s['ready'] else np.nan
        valid=bool(s['ready']) and dt<=b+1e-8
        out[b]=dict(ready=valid,time_ms=dt if valid else np.nan,
            centers=s['centers'] if valid else None,
            stage=('exact_hartigan_'+str(s['stage'])) if valid else 'TIMEOUT')
    return out


def hartigan_rows(dataset,seed,X,V,T,k,budgets=BUDGETS):
    """Rows match v157 schema; independent runs with init-only + truncated paths."""
    rows=[]
    for kind in INITS:
        expected=v157.hash_centers(v157.shared_centers(X,k,seed,kind))
        for name in HARTIGAN:
            if name=='Hartigan-fullK' and sparse.issparse(X):continue
            initial_centers,dt,init_hash=v157._initial_only(X,k,seed,kind)
            assert init_hash==expected
            train,val,test=v157._score_all(X,V,T,initial_centers)
            for row in v157._checkpoint_rows(dataset,seed,kind,expected,name,0,dt,initial_centers,
                     'COMPLETE','INIT_ONLY_SHARED_NOT_OFFICIAL_FIT',budgets):
                if row['ready']:row.update(train=train,val=val,test=test)
                rows.append(row)
            snaps=fit_hartigan(X,k,seed,kind,budgets,variant=name)
            for b in budgets:
                s=snaps[b];valid=bool(s['ready']) and np.isfinite(s['time_ms']) and s['time_ms']<=b+1e-8
                a,v,t=v157._score_all(X,V,T,s['centers'] if valid else None)
                rows.append(dict(dataset=dataset,seed=seed,init=kind,init_sha256=expected,
                     method=name,iterations=-1,budget_ms=float(b),
                     status='COMPLETE' if valid else 'TIMEOUT',ready=bool(valid),
                     time_ms=float(s['time_ms']) if valid else np.nan,
                     train=a,val=v,test=t,stage=s.get('stage','') if valid else 'TIMEOUT',
                     init_included=True))
    return rows


def warmup():
    csr_engine.warmup()
    # Precompile v148's dense kernels off the stopwatch, all-K path included.
    X,_,_,k=v157.rda_datasets.make_data('digits_k16', 949000)
    _=fit_hartigan(X,k,949000,'random',(100.,),'Hartigan-controlled')
    _=fit_hartigan(X,k,949000,'random',(100.,),'Hartigan-converged')
    _=fit_hartigan(X,k,949000,'random',(100.,),'Hartigan-fullK')
