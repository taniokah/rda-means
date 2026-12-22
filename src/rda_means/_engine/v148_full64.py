"""v135: v134-preserving fast start + long-time continuous reheating.

Sources faithfully reused:
  v132_early.fit(sweeps=0): float32 initial assignments, float64 sufficient stats.
  v132/CBI_v115 kernel: exact float64 single-point Hartigan SSE deltas.
  v128_reheat_wide: boundary-weighted Metropolis and q16 exact quench.

The two initial state preparation times are charged. Only the selected state
continues. Every event is a completed, best-training-state checkpoint within
ONE training invocation, not a fresh model trained for each budget.
No Lloyd reassignment is used within CBI. Initial k-means++ centers are supplied
and are excluded equally for CBI and all baselines.
"""
from __future__ import annotations
import sys, time, math
from pathlib import Path
import numpy as np
from .v132_early import fit as fit_initial, fused_stats
from numba import njit
from . import cbi_v115_candidates as cb

BUDGETS_MS = (
 .1,.2,.3,.4,.5,.8,1.,1.2,1.5,2.,2.5,3.,3.5,4.,4.5,5.,
 6.,7.,8.,9.,10.,11.,12.,13.,14.,15.,16.,17.,18.,19.,20.,
 22.,24.,26.,28.,30.,35.,40.,45.,50.,60.,75.,90.,100.,
 125.,150.,175.,200.,225.,250.,275.,300.,
 350.,400.,450.,500.,600.,700.,800.,900.,1000.,1200.,1500.,
 1800.,2000.,2400.,2800.,3200.
)
# The original 14 temperatures are UNCHANGED through v134's early stages.
HEATS = (1.,2.,4.,8.,12.,16.,24.,32.,16.,8.,24.,48.,12.,4.)
HEATS_AFTER = {
    'cyclic': HEATS,
    'high': (8.,16.,24.,48.,64.,32.,16.,8.,4.,12.,32.,48.,24.,8.),
    'cool': (1.,2.,4.,8.,12.,8.,4.,2.,1.,4.,8.,12.,4.,1.),
}



def _topq_float32(X32, S, N, q):
    # Full dimension ranking only; float64 Hartigan move decision is unchanged.
    C = np.ascontiguousarray(S/N[:,None], np.float32)
    sc = X32 @ C.T
    sc *= -2.
    sc += np.einsum('ij,ij->i', C, C)[None,:]
    if q >= len(N):
        return np.ascontiguousarray(np.argsort(sc,axis=1),np.int32)
    return np.ascontiguousarray(np.argpartition(sc,q-1,axis=1)[:,:q],np.int32)


def _topq_float64(X64, S, N, q):
    # Full-width ranking under float64; acceptance/SSE updates stay exact float64.
    C = np.ascontiguousarray(S/N[:,None], np.float64)
    sc = X64 @ C.T
    sc *= -2.
    sc += np.einsum('ij,ij->i', C, C)[None,:]
    if q >= len(N):
        return np.ascontiguousarray(np.argsort(sc,axis=1),np.int32)
    return np.ascontiguousarray(np.argpartition(sc,q-1,axis=1)[:,:q],np.int32)


@njit(cache=True)
def fused_stats_two(X, L0, L1, k):
    n,d=X.shape
    S0=np.zeros((k,d),np.float64);S1=np.zeros((k,d),np.float64)
    N0=np.zeros(k,np.int64);N1=np.zeros(k,np.int64)
    XX=np.zeros(n,np.float64)
    for i in range(n):
        a=L0[i];b=L1[i]
        N0[a]+=1;N1[b]+=1
        for h in range(d):
            v=X[i,h]
            XX[i]+=v*v
            S0[a,h]+=v;S1[b,h]+=v
    return S0,N0,S1,N1,XX

def _prepare_batched(X0, initial_centers, seeds, mode, initial_precision="f32"):
    """One BLAS initial-score matrix for TWO starts; same assigned-SSE rule.

    Batched exact returns the v133-selected start and exact statistics.
    Proxy uses only initial-centroid SSE for start selection, then builds a
    single exact state; quality may differ and is evaluated separately.
    """
    X32=np.ascontiguousarray(X0,np.float32)
    X=np.ascontiguousarray(X0,np.float64)
    k=len(initial_centers[0]);n=len(X32)
    c0=np.ascontiguousarray(initial_centers[0],np.float32)
    c1=np.ascontiguousarray(initial_centers[1],np.float32)
    if len(c1)!=k:raise ValueError('Unequal center count')
    if initial_precision == 'f64':
        # Input samples and matched kmeans++ centers are identical for all variants;
        # only arithmetic precision changes (no extra information added to data).
        C=np.ascontiguousarray(np.concatenate((c0,c1),axis=0),np.float64)
        scores=X@C.T
    elif initial_precision == 'f32':
        C=np.ascontiguousarray(np.concatenate((c0,c1),axis=0),np.float32)
        scores=X32@C.T
    else:
        raise ValueError(initial_precision)
    scores *= -2.
    scores += np.einsum('ij,ij->i',C,C)[None,:]
    L0=np.ascontiguousarray(scores[:,:k].argmin(axis=1),np.int32)
    L1=np.ascontiguousarray(scores[:,k:].argmin(axis=1),np.int32)
    if mode=='batched_exact':
        S0,N0,S1,N1,XX=fused_stats_two(X,L0,L1,k)
        if np.any(N0==0) or np.any(N1==0):
            # Match v132_early's deterministic empty-cluster repair exactly.
            for L,N in ((L0,N0),(L1,N1)):
                if np.any(N==0):
                    for a in np.flatnonzero(N==0):
                        owner=int(np.argmax(N))
                        j=int(np.flatnonzero(L==owner)[-1])
                        L[j]=a
                        N[owner]-=1
                        N[a]+=1
            S0,N0,S1,N1,XX=fused_stats_two(X,L0,L1,k)
        Q0=np.einsum('ij,ij->i',S0,S0);Q1=np.einsum('ij,ij->i',S1,S1)
        assigned_sses=[float(XX.sum()-np.sum(Q0/N0)),float(XX.sum()-np.sum(Q1/N1))]
        winner=int(np.argmin(assigned_sses))
        L,S,N,Q=(L0,S0,N0,Q0) if winner==0 else (L1,S1,N1,Q1)
    elif mode=='batched_proxy':
        assigned_sses=[float(scores[:,:k].min(axis=1).sum()),float(scores[:,k:].min(axis=1).sum())]
        winner=int(np.argmin(assigned_sses))
        L=L0 if winner==0 else L1
        S,N,XX=fused_stats(X,L,k)
        if np.any(N==0):
            for a in np.flatnonzero(N==0):
                owner=int(np.argmax(N))
                j=int(np.flatnonzero(L==owner)[-1])
                L[j]=a;N[owner]-=1;N[a]+=1
            S,N,XX=fused_stats(X,L,k)
        Q=np.einsum('ij,ij->i',S,S)
    else:raise ValueError(mode)
    p=np.random.default_rng(int(seeds[winner])).permutation(n)
    order=np.ascontiguousarray(p[np.argsort(-XX[p],kind='stable')],np.int32)
    return (X,X32,XX,L,S,N,Q,order),winner,assigned_sses


def fit_path(X0, initial_centers, seeds, budgets=BUDGETS_MS, *,
             chunk=1024, greedy_sweeps=4, q_greedy=4,
             qmeta=24, qrepair=16, proposal_fraction=.55,
             max_reheats=1000, patience=10000, reheat=True, init_mode='batched_exact',
             long_schedule='cyclic', ranking_policy='f64', qrepair_first=None, qrepair_second=None,
             initial_precision='f32', greedy_precision='f32', ranker=None):
    """Returns (events, snapshots, diagnostics), each with measured FIT time.

    ``initial_centers`` is a list of two precomputed k-means++ center arrays.
    At every budget, choose only an event COMPLETED by that deadline.
    Unready budgets explicitly have no center/MSE and are excluded from plots.
    Long atomic operations may overrun the maximum requested budget; those
    results are NOT mislabeled as achieved within the budget.
    """
    if ranker is not None and (init_mode != 'random_single' or ranking_policy != 'f64' or greedy_precision != 'f32'):
        raise ValueError('Dense GPU expects the single-start public ranking policy')
    if ranking_policy not in ('f64','repair32','meta_repair32'): raise ValueError(ranking_policy)
    if initial_precision not in ('f32','f64') or greedy_precision not in ('f32','f64'): raise ValueError('precision')
    qrepair_first = qrepair if qrepair_first is None else int(qrepair_first)
    qrepair_second = qrepair if qrepair_second is None else int(qrepair_second)
    if not (qrepair_first >= 1 and qrepair_second >= 1): raise ValueError('invalid quench q')
    budgets = tuple(sorted(set(map(float,budgets))))
    if not budgets or budgets[0] <= 0: raise ValueError('Positive budgets required')
    if len(initial_centers) != len(seeds) or len(initial_centers) < 2:
        raise ValueError('At least two matched initialization centers and seeds required')
    if chunk < 1: raise ValueError('chunk must be >=1')
    if long_schedule not in HEATS_AFTER: raise ValueError('Unknown schedule: '+str(long_schedule))
    tick = time.perf_counter()
    elapsed = lambda: (time.perf_counter()-tick)*1000.
    if ranker is not None:
        from .cbi_random_init_v150 import prep_one
        (X,X32,XX,L,S,N,Q,order),winner,assigned_sses=prep_one(
            X0,initial_centers,seeds,init_mode,initial_precision,ranker=ranker)
    elif init_mode=='legacy':
        states, assigned_sses = [], []
        for C0, seed in zip(initial_centers,seeds):
            _, info = fit_initial(X0,C0,int(seed),sweeps=0,q=q_greedy,
                                  select='top2',return_info=True,return_state=True)
            states.append(info['state'])
            assigned_sses.append(float(info['online_sse']))
        winner = int(np.argmin(assigned_sses))
        X, X32, XX, L, S, N, Q, order = states[winner]
    else:
        (X,X32,XX,L,S,N,Q,order),winner,assigned_sses=_prepare_batched(X0,initial_centers,seeds,init_mode,initial_precision=initial_precision)
    n, d = X.shape; k = len(N)
    best_online = float(XX.sum()-np.sum(Q/N))
    bestC = (S/N[:,None]).copy()
    events = []
    def put(stage, *, sweep=0, heat=0, moved=0, current_valid=True):
        nonlocal bestC, best_online
        if current_valid:
            sse = float(XX.sum()-np.sum(Q/N))
            if sse < best_online - 1e-9:
                best_online = sse
                bestC = (S/N[:,None]).copy()
        # Event time is AFTER snapshot copying/bookkeeping; charged as fitting.
        events.append(dict(time_ms=elapsed(),stage=stage,centers=bestC,
                           sweep=sweep,heat=heat,moved=moved,
                           selected_start=winner,assigned_sse=best_online))
    put('selected_initial_state')
    deadline = budgets[-1]
    swept = 0
    for ep in range(greedy_sweeps):
        if elapsed() >= deadline: break
        q = min(k,q_greedy)
        candidates = (ranker.find(X32,S,N,q,'greedy') if ranker is not None else
                      _topq_float32(X32,S,N,q) if greedy_precision == 'f32'
                      else _topq_float64(X,S,N,q))
        moved = 0
        for j in range(0,n,chunk):
            if elapsed() >= deadline: break
            moved += int(cb.sweep(X,XX,L,S,N,Q,order[j:j+chunk],candidates))
            put('greedy_q4',sweep=ep+1,moved=moved)
        swept = ep+1
        if moved == 0 and ep >= 2: break
    # Continue the SAME state (no reinitialization or second fresh CBI fit).
    reheats_done=0
    if reheat and elapsed()<deadline:
        best_state = (L.copy(),S.copy(),N.copy(),Q.copy())
        # In late-stage model selection, use actual TRAIN nearest-centroid MSE;
        # its evaluation cost is included in fitting time.
        best_train = float(cb.mse(X,bestC))
        r = np.random.default_rng(int(seeds[winner])+9193)
        q0=min(k,qmeta)
        cs = (ranker.find(X,S,N,q0,'energy') if ranker is not None else
              _topq_float32(X32,S,N,q0) if ranking_policy=='meta_repair32'
              else cb.candidates(X,S,N,q0))
        ids=np.ascontiguousarray(r.choice(n,min(n,256),replace=False),np.int32)
        picks=np.ascontiguousarray(r.integers(cs.shape[1],size=len(ids)),np.int32)
        ds=cb.sample_deltas(X,XX,L,S,N,Q,ids,cs,picks)
        pos=ds[ds>1e-10]
        energy=float(np.median(pos)) if len(pos) else max(float(np.median(np.abs(ds))),1e-6)
        temperature=max(energy,1e-10)/(-math.log(.30))
        stale=0
        for episode in range(max_reheats):
            if elapsed() >= deadline or stale >= patience: break
            # Restore best state instead of restarting from initial centers.
            L[:],S[:],N[:],Q[:] = best_state
            if ranker is not None:
                cs,margin=ranker.find(X,S,N,q0,'proposal')
            else:
                C=S/N[:,None]
                scores=np.einsum('ij,ij->i',C,C)[None,:]-2.*(X@C.T)
                if ranking_policy=='meta_repair32':
                    cs=_topq_float32(X32,S,N,q0)
                elif q0<k: cs=np.ascontiguousarray(np.argpartition(scores,q0-1,axis=1)[:,:q0],np.int32)
                else: cs=np.ascontiguousarray(np.argsort(scores,axis=1),np.int32)
                two=np.partition(scores,1,axis=1)[:,:2]
                margin=two[:,1]-two[:,0]
            scale=max(float(np.quantile(margin,.25)),1e-9)
            weights=np.exp(-margin/scale)
            prob=.3/n+.7*weights/max(float(weights.sum()),1e-300)
            prob/=prob.sum()
            count=min(n,max(1,int(round(proposal_fraction*n))))
            ids=np.ascontiguousarray(r.choice(n,count,replace=False,p=prob),np.int32)
            picks=np.ascontiguousarray(r.integers(cs.shape[1],size=count),np.int32)
            uniform=np.ascontiguousarray(r.random(count),np.float64)
            temp=temperature*(HEATS[episode] if episode < len(HEATS) else HEATS_AFTER[long_schedule][(episode-len(HEATS))%len(HEATS_AFTER[long_schedule])])
            mm,up=cb.metropolis(X,XX,L,S,N,Q,ids,cs,picks,uniform,max(temp,1e-12))
            # Do not publish a worse intermediate Metropolis state.
            for rr in range(2):
                if elapsed() >= deadline: break
                q_this = qrepair_first if rr == 0 else qrepair_second
                repair = (ranker.find(X,S,N,min(k,q_this),'repair') if ranker is not None else
                          _topq_float32(X32,S,N,min(k,q_this)) if ranking_policy!='f64'
                          else cb.candidates(X,S,N,min(k,q_this)))
                for j in range(0,n,chunk):
                    if elapsed() >= deadline: break
                    cb.sweep(X,XX,L,S,N,Q,order[j:j+chunk],repair)
                # The state is not published until full repair pass ends.
                if elapsed() >= deadline: break
                now=float(XX.sum()-np.sum(Q/N))
                # Greedy repair should never increase assigned SSE.
                if rr>0 and now>before+1e-7*max(1.,abs(before)):
                    raise AssertionError('Quench increased assigned SSE')
                before=now
            if elapsed() >= deadline: break
            currentC=(S/N[:,None]).copy()
            train=float(cb.mse(X,currentC))  # charged to fitting
            if train < best_train - 1e-9:
                best_train=train
                bestC=currentC
                best_online=float(XX.sum()-np.sum(Q/N))
                best_state=(L.copy(),S.copy(),N.copy(),Q.copy())
                stale=0
            else:
                stale+=1
            reheats_done=episode+1
            put('reheat_and_exact_quench',sweep=swept,heat=reheats_done,
                moved=int(mm),current_valid=False)
    # Query the actual history without re-running training.
    snapshots=[]
    for budget in budgets:
        eligible=[e for e in events if e['time_ms'] <= budget]
        if not eligible:
            snapshots.append(dict(budget_ms=budget,ready=False,time_ms=np.nan,
                                  centers=None,stage='not_ready',sweep=0,heat=0,
                                  selected_start=winner))
        else:
            last=eligible[-1]
            snapshots.append(dict(budget_ms=budget,ready=True,**last))
    diag=dict(selected_start=winner,initial_assigned_sse=assigned_sses,
              actual_total_ms=elapsed(),events=len(events),reheats=reheats_done,
              complete_to_budget=bool(elapsed()>=deadline or stale>=patience if reheat else elapsed()>=deadline),
              last_budget_ms=deadline,long_schedule=long_schedule)
    diag.update(initial_precision=initial_precision, greedy_precision=greedy_precision,
                ranking_policy=ranking_policy,qrepair_first=qrepair_first,
                qrepair_second=qrepair_second,qmeta=qmeta)
    return events,snapshots,diag
