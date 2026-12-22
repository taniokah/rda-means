import time
import numpy as np
from contextlib import contextmanager
from . import v148_full64 as cbi
BUDGETS=(5.,50.,500.,1000.,2000.)

def prep_one(X0,center,seeds,mode,initial_precision='f32',ranker=None):
    assert mode in ('random_single','random_partition')
    X=np.ascontiguousarray(X0,np.float64);X32=np.ascontiguousarray(X0,np.float32)
    k=len(center[0]);n=len(X)
    if mode=='random_partition':
        labels=np.ascontiguousarray(np.random.default_rng(int(seeds[0])).integers(k,size=n),np.int32)
    else:
        C=np.ascontiguousarray(center[0],np.float32)
        if ranker is None:
            scores=X32@C.T
            scores *= -2.
            scores += np.einsum('ij,ij->i',C,C)[None,:]
            labels=np.ascontiguousarray(np.argmin(scores,axis=1),np.int32)
        else:
            labels=ranker.initial(X32,C)
    S,N,XX=cbi.fused_stats(X,labels,k)
    if np.any(N==0):
        for a in np.flatnonzero(N==0):
            owner=int(np.argmax(N));i=int(np.flatnonzero(labels==owner)[-1]);labels[i]=a
            N[owner]-=1;N[a]+=1
        S,N,XX=cbi.fused_stats(X,labels,k)
    Q=np.einsum('ij,ij->i',S,S)
    # Use sequential indices to avoid a full random permutation/sort at very short budgets.
    order=np.arange(n,dtype=np.int32)
    return (X,X32,XX,labels,S,N,Q,order),0,[float(XX.sum()-np.sum(Q/N))]


@contextmanager
def patch_one():
    old=cbi._prepare_batched
    cbi._prepare_batched=prep_one
    try:yield
    finally:cbi._prepare_batched=old


def make_initials(X,k,seed,nstarts):
    tick=time.perf_counter()
    rng=np.random.default_rng(seed*1129+43)
    cs=[]
    for j in range(nstarts):
        idx=rng.choice(len(X),k,replace=False)
        cs.append(np.ascontiguousarray(X[idx],np.float32))
    initial_ms=1000*(time.perf_counter()-tick)
    ss=[seed*193+j*31 for j in range(nstarts)]
    return cs,ss,initial_ms


def run_cbi(X,cc,ss,init_ms,budgets=BUDGETS,mode='two',chunk=256,q=4,*,ranker=None):
    allowed=tuple(x-init_ms for x in budgets if x>init_ms)
    if not allowed:return {x:dict(ready=False,time_ms=np.nan,centers=None,stage='init_late') for x in budgets}
    opts=dict(ranker=ranker,chunk=chunk,greedy_sweeps=4,q_greedy=q,qmeta=24,qrepair=16,
              qrepair_first=(8 if len(cc[0])>=64 else 16),qrepair_second=16,
              proposal_fraction=.55,long_schedule='high',ranking_policy='f64',
              max_reheats=1000,patience=10000,initial_precision='f32',greedy_precision='f32')
    if mode=='two':
        events, snaps, diag=cbi.fit_path(X,cc,ss,budgets=allowed,init_mode='batched_exact',**opts)
    else:
        with patch_one():
            # fit_path requires two starts; the adapter only processes one in init_mode=random_single.
            events,snaps,diag=cbi.fit_path(X,[cc[0],cc[0]],[ss[0],ss[0]],
                 budgets=allowed,init_mode=('random_partition' if mode=='partition' else 'random_single'),**opts)
    it=iter(snaps);out={}
    for b in budgets:
        if b<=init_ms:out[b]=dict(ready=False,time_ms=np.nan,centers=None,stage='init_late');continue
        s=next(it)
        tm=init_ms+float(s['time_ms']) if s['ready'] else np.nan
        good=bool(s['ready']) and tm<=b+1e-7
        out[b]=dict(ready=good,time_ms=tm if good else np.nan,centers=s['centers'] if good else None,stage=s['stage'] if good else 'not_ready')
    return out

