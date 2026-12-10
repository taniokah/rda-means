
"""Standalone exploratory CBI-means variant study; NOT the preserved v114 code.
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python cbi_candidate_pilot.py --seeds 6
"""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[v]='1'
import time, argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits,threadpool_info
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests

SPECS={
'digits_k8':('digits',0,0,8), 'digits_k16':('digits',0,0,16), 'digits_k32':('digits',0,0,32),
'gauss_n1200_d16_k16':('gaussian',1200,16,16),
'gauss_n1200_d64_k16':('gaussian',1200,64,16),
'gauss_n1200_d128_k32':('gaussian',1200,128,32),
'gauss_n5000_d96_k64':('gaussian',5000,96,64),
'gauss_n10000_d128_k64':('gaussian',10000,128,64)}

def make_data(name,seed):
    kind,n,d,k=SPECS[name];rg=np.random.default_rng(seed+9127)
    if kind=='digits':
        digits=load_digits();X=np.asarray(digits.data,np.float32)/16.;y=digits.target
        x0,te,y0,yt=train_test_split(X,y,test_size=.15,random_state=seed,stratify=y)
        tr,va,_,_=train_test_split(x0,y0,test_size=.15/.85,random_state=seed+1,stratify=y0)
        return np.ascontiguousarray(tr),np.ascontiguousarray(va),np.ascontiguousarray(te),k
    nv=max(100,n//4);nt=nv
    components=max(10,int(1.35*k));scale=1.2*np.sqrt(32/d)
    mu=rg.normal(0,scale,(components,d));weights=rg.dirichlet(np.full(components,3.))
    labs=rg.choice(components,size=n+nv+nt,p=weights)
    x=(mu[labs]+rg.normal(0,1.05,(n+nv+nt,d))).astype(np.float32)
    return np.ascontiguousarray(x[:n]),np.ascontiguousarray(x[n:n+nv]),np.ascontiguousarray(x[n+nv:]),k

def mse(X,C):
    Z=np.asarray(X,dtype=np.float64); C=np.asarray(C,dtype=np.float64)
    d2=np.einsum('ij,ij->i',Z,Z)[:,None]+np.einsum('ij,ij->i',C,C)[None,:]-2*(Z@C.T)
    return float(np.maximum(d2.min(axis=1),0).mean())

@njit(cache=True)
def sums_numba(X,L,k):
    n,d=X.shape;S=np.zeros((k,d),np.float64);N=np.zeros(k,np.int64)
    for i in range(n):
        j=L[i];N[j]+=1
        for h in range(d):S[j,h]+=X[i,h]
    return S,N

@njit(cache=True)
def sweep(X,XX,L,S,N,Q,order,cs):
    n,d=X.shape;nc=cs.shape[1];moved=0
    for t in range(len(order)):
        i=order[t];a=L[i];na=N[a]
        if na<=1:continue
        x2=XX[i];da=0.
        for h in range(d):da+=X[i,h]*S[a,h]
        remove=na/(na-1.)*(x2+Q[a]/(na*na)-2*da/na)
        best=-1;best_cost=remove-1e-12*(1.+abs(remove));bd=0.
        for r in range(nc):
            j=cs[i,r]
            if j==a:continue
            nj=N[j];dot=0.
            for h in range(d):dot+=X[i,h]*S[j,h]
            if nj>0:cost=nj/(nj+1.)*(x2+Q[j]/(nj*nj)-2*dot/nj)
            else:cost=0.
            if cost<best_cost:
                best=j;best_cost=cost;bd=dot
        if best<0:continue
        Q[a]+=x2-2*da;Q[best]+=x2+2*bd
        N[a]-=1;N[best]+=1
        for h in range(d):
            z=X[i,h];S[a,h]-=z;S[best,h]+=z
        L[i]=best;moved+=1
    return moved

def candidates(X,S,N,q):
    C=S/N[:,None]
    scores=np.sum(C*C,axis=1)[None,:]-2*(X@C.T)
    if q>=len(N):return np.ascontiguousarray(np.argsort(scores,axis=1),dtype=np.int32)
    return np.ascontiguousarray(np.argpartition(scores,q-1,axis=1)[:,:q],dtype=np.int32)

def fit_cbi(X0,C0,seed,qplan=(2,4,4,4),cache_plan='smart',order_mode='norm_desc',max_extra=0,return_checkpoints=False,return_state=False):
    t0=time.perf_counter();X=np.ascontiguousarray(X0,dtype=np.float64)
    C0=np.ascontiguousarray(C0,dtype=np.float64)
    n=len(X);k=len(C0)
    dis=np.einsum('ij,ij->i',C0,C0)[None,:]-2*(X@C0.T)
    L=np.asarray(np.argmin(dis,axis=1),dtype=np.int32)
    S,N=sums_numba(X,L,k)
    if np.any(N==0):
        # kmeans++ typically gives no empty; retain correctness if rare
        for a in np.flatnonzero(N==0):
            source=np.argmax(N);idx=np.flatnonzero(L==source)[-1]
            L[idx]=a; S,N=sums_numba(X,L,k)
    XX=np.einsum('ij,ij->i',X,X)
    Q=np.einsum('ij,ij->i',S,S)
    rg=np.random.default_rng(seed)
    p=rg.permutation(n)
    if order_mode=='norm_desc':order=np.ascontiguousarray(p[np.argsort(-XX[p],kind='stable')],np.int32)
    elif order_mode=='norm_asc':order=np.ascontiguousarray(p[np.argsort(XX[p],kind='stable')],np.int32)
    else:order=np.ascontiguousarray(p,np.int32)
    cache=None;prev_m=n;prev_ep=-1;last_q=-1
    checkpoints=[]
    for ep,q in enumerate(qplan):
        q=min(q,k)
        if cache_plan=='always' or cache is None or q!=last_q or ep-prev_ep>=2 or prev_m/n>.15:
            cache=candidates(X,S,N,q);prev_ep=ep
        before=XX.sum()-np.sum(Q/N)
        m=sweep(X,XX,L,S,N,Q,order,cache)
        if m==0 and cache_plan=='smart' and ep!=prev_ep:
            cache=candidates(X,S,N,q);prev_ep=ep
            m=sweep(X,XX,L,S,N,Q,order,cache)
        after=XX.sum()-np.sum(Q/N)
        if after>before+1e-7*max(1.,abs(before)):
            raise AssertionError('online SSE increased')
        prev_m=m;last_q=q
        if return_checkpoints:
            checkpoints.append((ep+1,(time.perf_counter()-t0)*1e3,(S/N[:,None]).copy(),m))
    state=(X,XX,L,S,N,Q,order) if return_state else None
    return (S/N[:,None]).copy(),(time.perf_counter()-t0)*1e3,(state if return_state else checkpoints)


@njit(cache=True)
def sample_deltas(X,XX,L,S,N,Q,ids,cs,picks):
    d=X.shape[1];out=np.zeros(len(ids),np.float64)
    for t in range(len(ids)):
        i=ids[t];a=L[i];b=cs[i,picks[t]%cs.shape[1]]
        if a==b or N[a]<=1:continue
        x2=XX[i];na=N[a];nb=N[b];xa=0.;xb=0.
        for h in range(d):
            xa+=X[i,h]*S[a,h];xb+=X[i,h]*S[b,h]
        loss=na/(na-1.)*(x2+Q[a]/(na*na)-2.*xa/na)
        gain=nb/(nb+1.)*(x2+Q[b]/(nb*nb)-2.*xb/nb)
        out[t]=gain-loss
    return out

@njit(cache=True)
def metropolis(X,XX,L,S,N,Q,ids,cs,picks,uniforms,T):
    d=X.shape[1];moved=0;uphill=0
    for t in range(len(ids)):
        i=ids[t];a=L[i];b=cs[i,picks[t]%cs.shape[1]]
        if a==b or N[a]<=1:continue
        x2=XX[i];na=N[a];nb=N[b];xa=0.;xb=0.
        for h in range(d):
            xa+=X[i,h]*S[a,h];xb+=X[i,h]*S[b,h]
        loss=na/(na-1.)*(x2+Q[a]/(na*na)-2.*xa/na)
        gain=nb/(nb+1.)*(x2+Q[b]/(nb*nb)-2.*xb/nb)
        delta=gain-loss
        if delta>0.:
            p=np.exp(-min(700.,delta/max(T,1e-300)))
            if uniforms[t]>=p:continue
            uphill+=1
        Q[a]+=x2-2.*xa;Q[b]+=x2+2.*xb
        N[a]-=1;N[b]+=1
        for h in range(d):
            z=X[i,h];S[a,h]-=z;S[b,h]+=z
        L[i]=b;moved+=1
    return moved,uphill

def fit_deep(X0,C0,seed,base_plan=(2,4,4,4),cycles=5,proposal_fraction=.05,qmeta=6,qrepair=4,stop_after=0):
    early,initial_ms,state=fit_cbi(X0,C0,seed,base_plan,return_state=True)
    X,XX,L,S,N,Q,order=state
    t0=time.perf_counter();k=len(N);n=len(X)
    rng=np.random.default_rng(seed+9193)
    bestC=early.copy();best=mse(X,bestC)
    for r in range(2):
        cs=candidates(X,S,N,min(k,4));m=sweep(X,XX,L,S,N,Q,order,cs)
        C=(S/N[:,None]).copy();err=mse(X,C)
        if err<best:best=err;bestC=C
        if m==0:break
    cs=candidates(X,S,N,min(k,qmeta))
    panel=min(n,256)
    ids=np.ascontiguousarray(rng.choice(n,panel,replace=False),np.int32)
    picks=np.ascontiguousarray(rng.integers(cs.shape[1],size=panel),np.int32)
    deltas=sample_deltas(X,XX,L,S,N,Q,ids,cs,picks)
    positive=deltas[deltas>1e-10]
    scale=float(np.median(positive)) if len(positive) else max(float(np.median(np.abs(deltas))),1e-6)
    tbase=scale/(-np.log(.3))
    multipliers=(.55,1.35,1.35,.38,.12)
    logs=[]
    for r in range(cycles):
        cs=candidates(X,S,N,min(k,qmeta))
        count=min(n,max(1,int(round(n*proposal_fraction))))
        ids=np.ascontiguousarray(rng.choice(n,count,replace=False),np.int32)
        picks=np.ascontiguousarray(rng.integers(cs.shape[1],size=count),np.int32)
        uniforms=np.ascontiguousarray(rng.random(count),np.float64)
        moves,up=metropolis(X,XX,L,S,N,Q,ids,cs,picks,uniforms,max(tbase*multipliers[r%len(multipliers)],1e-12))
        cs=candidates(X,S,N,min(k,qrepair));m=sweep(X,XX,L,S,N,Q,order,cs)
        if (r+1)%5==0:
            cs=candidates(X,S,N,min(k,qrepair));m+=sweep(X,XX,L,S,N,Q,order,cs)
        C=(S/N[:,None]).copy();err=mse(X,C)
        if err<best:best=err;bestC=C
        logs.append((r,moves,up,m,err,best))
    return bestC,initial_ms+(time.perf_counter()-t0)*1e3,logs

POLICIES={
    'CBI_q2_2':(2,2),
    'CBI_q2q4_3':(2,4,4),
    'CBI_q2q4_4':(2,4,4,4),
    'CBI_q2q4_5':(2,4,4,4,4),
    'CBI_q2q4_6':(2,4,4,4,4,4),
    'CBI_q2q4q8_4':(2,4,4,8),
    'CBI_q4_4':(4,4,4,4),
    'CBI_q4_5':(4,4,4,4,4),
    'CBI_q4_6':(4,4,4,4,4,4),
    'CBI_q8_4':(8,8,8,8),
    'CBI_q8_6':(8,8,8,8,8,8),
    'CBI_q4q8_5':(4,4,8,8,8),
    'CBI_q2q8_5':(2,8,8,8,8),
    'Lloyd5_CBIq4_2':(4,4),
    'Lloyd10_CBIq4_2':(4,4),
    'CBI_deep5':(2,4,4,4),
    'CBI_deep10':(2,4,4,4),
    'CBI_match':(4,4,4,4),  # deterministic, n/d-gated preset for independent confirmation
}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seedstart',type=int,default=321001);ap.add_argument('--seeds',type=int,default=4);ap.add_argument('--starts',type=int,default=2);ap.add_argument('--outdir',default='/mnt/data/cbi_pilot_results');ap.add_argument('--datasets',default='all');ap.add_argument('--policies',default='all');args=ap.parse_args()
    out=Path(args.outdir);out.mkdir(exist_ok=True,parents=True)
    datasets=list(SPECS) if args.datasets=='all' else args.datasets.split(',')
    active=list(POLICIES) if args.policies=='all' else args.policies.split(',')
    methods=['Lloyd20']+active
    rows=[]
    with threadpool_limits(limits=1):
        # precompile identical shapes before any measurement
        xx=np.random.default_rng(100).normal(size=(256,16)).astype('float32');cc=xx[:8].copy()
        for m in active:
            if m.startswith('CBI_deep'):fit_deep(xx,cc,9901,cycles=5)
            else:fit_cbi(xx,cc,9901,POLICIES[m])
        print('Warmed; start',list(threadpool_info())[:2],flush=True)
        for ds in datasets:
            tds=time.perf_counter()
            for seed in range(args.seedstart,args.seedstart+args.seeds):
                X,V,Te,k=make_data(ds,seed)
                for start in range(args.starts):
                    C0,_=kmeans_plusplus(X,n_clusters=k,random_state=seed*1009+start*991)
                    C0=np.ascontiguousarray(C0,np.float32)
                    ss=seed*193+start*31
                    for method in np.random.default_rng(seed*401+start*1231).permutation(methods):
                        if method=='Lloyd20':
                            t0=time.perf_counter()
                            C=KMeans(n_clusters=k,init=C0.copy(),n_init=1,max_iter=20,tol=1e-7,algorithm='lloyd').fit(X).cluster_centers_
                            ms=(time.perf_counter()-t0)*1e3
                        elif method=='CBI_match':
                            n,d=X.shape
                            plan=(4,4,4,4) if (n>=5000 or d<128) else (2,4,4)
                            C,ms,_=fit_cbi(X,C0,ss,qplan=plan)
                        elif method.startswith('CBI_deep'):
                            cy=5 if method.endswith('5') else 10
                            C,ms,_=fit_deep(X,C0,ss,cycles=cy)
                        elif method.startswith('Lloyd5_') or method.startswith('Lloyd10_'):
                            max_iter=5 if method.startswith('Lloyd5_') else 10
                            t0=time.perf_counter()
                            CL=KMeans(n_clusters=k,init=C0.copy(),n_init=1,max_iter=max_iter,tol=1e-7,algorithm='lloyd').fit(X).cluster_centers_
                            C,_,_=fit_cbi(X,CL,ss,qplan=POLICIES[method])
                            ms=(time.perf_counter()-t0)*1e3
                        else:
                            C,ms,_=fit_cbi(X,C0,ss,qplan=POLICIES[method])
                        rows.append(dict(dataset=ds,seed=seed,start=start,method=method,time_ms=ms,train=mse(X,C),val=mse(V,C),test=mse(Te,C)))
                print('done',ds,seed,round(time.perf_counter()-tds,2),'s',flush=True)
            pd.DataFrame(rows).to_csv(out/'raw_partial.csv',index=False)
    raw=pd.DataFrame(rows);raw.to_csv(out/'raw.csv',index=False)
    best=raw.loc[raw.groupby(['dataset','seed','method']).train.idxmin()].copy()
    times=raw.groupby(['dataset','seed','method']).time_ms.sum()
    best['time_ms']=[times.loc[(r.dataset,r.seed,r.method)] for r in best.itertuples()]
    best.to_csv(out/'best.csv',index=False)
    smry=best.groupby(['dataset','method']).agg(n=('seed','nunique'),time_ms=('time_ms','mean'),train=('train','mean'),val=('val','mean'),test=('test','mean')).reset_index()
    smry.to_csv(out/'summary.csv',index=False)
    checks=[]
    for ds,g in best.groupby('dataset'):
        p=g.pivot(index='seed',columns='method',values=['time_ms','train','val','test'])
        for method in active:
            rec=dict(dataset=ds,method=method,baseline='Lloyd20');four=True
            for metric in ('time_ms','train','val','test'):
                a=p[metric][method].to_numpy();b=p[metric]['Lloyd20'].to_numpy();diff=a-b
                rec[metric+'_delta']=diff.mean();rec[metric+'_win_frac']=np.mean(diff<0);four&=(diff.mean()<0)
                rec[metric+'_p']=ttest_rel(a,b,alternative='less').pvalue if len(a)>2 else 1.
            rec['mean_all4']=four;checks.append(rec)
    checks=pd.DataFrame(checks)
    for meth,ids in checks.groupby('method').groups.items():
        ix=list(ids);ps=checks.loc[ix,[x+'_p' for x in ('time_ms','train','val','test')]].to_numpy().ravel()
        ad=multipletests(ps,method='holm')[1].reshape(len(ix),4)
        for i,m in enumerate(('time_ms','train','val','test')):checks.loc[ix,m+'_holm32']=ad[:,i]
    checks['all4_holm32']=(checks[[m+'_holm32' for m in ('time_ms','train','val','test')]]<.05).all(axis=1)
    checks.to_csv(out/'paired_holm32.csv',index=False)
    (out/'environment.json').write_text(json.dumps(dict(seeds=[args.seedstart,args.seedstart+args.seeds-1],starts=args.starts,datasets=datasets,methods=methods,threads=1,notes='Exploratory independent implementation of v97-style CBI; NOT byte-identical to v114; Faiss unavailable'),indent=2))
    print('SUMMARY:');print(smry.to_string(index=False));print('ALL 4 MEAN wins',checks[checks.mean_all4][['dataset','method']].to_string(index=False));print('HOLM all 4 wins',checks[checks.all4_holm32][['dataset','method']].to_string(index=False));print('Saved:',out)
