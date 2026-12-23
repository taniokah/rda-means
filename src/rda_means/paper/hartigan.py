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
from .._engine import rda_matched_init_v157 as v157
from .._engine import rda_v154_init_shared as csr_engine
from .._engine import cbi_random_init_v150 as dense_adapter
from .._engine import v148_full64 as dense_engine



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


