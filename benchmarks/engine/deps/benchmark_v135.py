"""v133 same-CPU official-Faiss experiment: one CBI trajectory and baseline grids.

CBI: prepare TWO initial states, choose smaller Train assigned SSE, continue ONE.
Baselines: train BOTH matched kmeans++ starts at each setting, choose by Train
nearest-centroid MSE, sum both training times. Time excludes common kmeans++
construction and posthoc evaluation; includes all internal learner operations.
No validation/test data are accessed during fit or parameter selection.
"""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
          'NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k] = os.environ.get('RDA_THREADS','1')
import sys, json, time, platform, hashlib, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits, threadpool_info
from sklearn.cluster import KMeans, MiniBatchKMeans, kmeans_plusplus
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from v135_anytime import fit_path, BUDGETS_MS

LLOYD_ITERS=(1,2,3,4,5,6,8,10,12,15,20,30,40,60,100)
EM_EPOCHS=(1,2,3,5,8,10,15,20,30,40,60,80)


def make_data(name,seed):
    if name=='digits_k16':
        z=load_digits();x=np.asarray(z.data,np.float32)/16.
        xx,tt,yy,yt=train_test_split(x,z.target,test_size=.15,random_state=seed,stratify=z.target)
        tr,va,_,_=train_test_split(xx,yy,test_size=.15/.85,random_state=seed+1,stratify=yy)
        return np.ascontiguousarray(tr),np.ascontiguousarray(va),np.ascontiguousarray(tt),16
    specs={'gauss_n5000_d96_k64':(5000,96,64),
           'gauss_n1200_d128_k32':(1200,128,32),
           'gauss_n10000_d96_k256':(10000,96,256)}
    if name not in specs:raise ValueError(name)
    n,d,k=specs[name];rg=np.random.default_rng(seed+9127)
    nv=max(100,n//4)
    components=max(10,int(1.35*k))
    mu=rg.normal(0,1.2*np.sqrt(32/d),(components,d))
    w=rg.dirichlet(np.full(components,3.))
    labs=rg.choice(components,size=n+2*nv,p=w)
    arr=(mu[labs]+rg.normal(0,1.05,(n+2*nv,d))).astype(np.float32)
    return np.ascontiguousarray(arr[:n]),np.ascontiguousarray(arr[n:n+nv]),np.ascontiguousarray(arr[n+nv:]),k


def mse(Z,C):
    Z=np.asarray(Z,np.float64);C=np.asarray(C,np.float64)
    # evaluation is outside fit timer; large sets scored in chunks
    c2=np.einsum('ij,ij->i',C,C);ss=0.
    for i in range(0,len(Z),4096):
        x=Z[i:i+4096]
        d2=np.einsum('ij,ij->i',x,x)[:,None]+c2[None,:]-2*(x@C.T)
        ss+=float(np.maximum(np.min(d2,axis=1),0).sum())
    return ss/len(Z)


def fit_baseline(family,setting,X,C0,ss,EM):
    t=time.perf_counter()
    if family in ('Lloyd','Elkan'):
        model=KMeans(n_clusters=len(C0),init=C0.copy(),n_init=1,
                 max_iter=int(setting),tol=1e-7,
                 algorithm='lloyd' if family=='Lloyd' else 'elkan',random_state=int(ss))
        C=model.fit(X).cluster_centers_
    elif family=='MiniBatch':
        model=MiniBatchKMeans(n_clusters=len(C0),init=C0.copy(),n_init=1,
              max_iter=int(setting),batch_size=min(1024,len(X)),tol=0.,
              max_no_improvement=None,reassignment_ratio=0.,random_state=int(ss))
        C=model.fit(X).cluster_centers_
    elif family.startswith('EM_'):
        if EM is None:raise RuntimeError('Official Faiss e-means is required for EM results')
        obj=EM(X.shape[1],len(C0),nepochs=int(setting),
               batch_law=family[3:],seed=int(ss),capture_assignments=False)
        C,_=obj.train(np.ascontiguousarray(X,np.float32),
                      init_centroids=np.ascontiguousarray(C0,np.float32))
    else:raise ValueError(family)
    return np.asarray(C),(time.perf_counter()-t)*1000.


def family_frontier(points):
    """Discrete non-dominated points on (time,Train MSE); no interpolation."""
    z=points.sort_values(['time_ms','train']).copy()
    good=[];best=float('inf')
    for row in z.itertuples():
        if float(row.train) < best-1e-10:
            good.append(row.Index);best=float(row.train)
    return z.loc[good]


def write_plots(summary, out, datasets, time_max=3200.):
    """Single UNBROKEN linear time axis, reaching the longest measured baseline.

    Different MSE endpoints are separate figures, but no temporal panel splits.
    All series use real measured time; user budgets do not become x coordinates.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import math
    colors=dict(CBI='#1565c0',Lloyd='#6d4c41',Elkan='#8e24aa',
                MiniBatch='#c2185b',EM_auto='#ef6c00',EM_quality='#2e7d32',
                EM_throughput='#d32f2f')
    front_rows=[]
    for ds in datasets:
        z=summary[(summary.dataset==ds)&(summary.n_seeds==summary.n_seeds.max())].copy()
        z=z[np.isfinite(z.time_ms)&np.isfinite(z.train)]
        if z.empty:continue
        xmax_req=max(float(time_max),float(z.time_ms.max()))
        step=200. if xmax_req<=3200 else (500. if xmax_req<=7000 else 1000.)
        xmax=step*math.ceil(xmax_req/step)
        for metric in ('train','val','test'):
            fig,ax=plt.subplots(figsize=(15.5,6.3))
            for fam,gr in z.groupby('family'):
                gr=gr.sort_values('time_ms').drop_duplicates(['time_ms',metric])
                if metric=='train':fw=family_frontier(gr)
                else:fw=gr
                ax.plot(fw.time_ms,fw[metric],'-o',markersize=3.5,
                        linewidth=2.2 if fam=='CBI' else 1.3,
                        label=fam,color=colors.get(fam))
            if metric=='train':
                f=family_frontier(z)
                ax.plot(f.time_ms,f.train,'k--',lw=1.7,
                        label='Observed global Pareto')
                for rr in f.itertuples():front_rows.append(dict(dataset=ds,
                       family=rr.family,setting=rr.setting,time_ms=rr.time_ms,
                       train=rr.train,val=rr.val,test=rr.test))
            ax.set_xlim(0,xmax)
            ax.set_xticks(np.arange(0,xmax+step/2,step))
            ax.set_xlabel('Actual fitting time (ms) | linear scale; two initializations charged')
            ax.set_ylabel(metric.title()+' MSE (lower is better)')
            ax.set_title(f'{ds} | v135 vs comparison methods | {metric} | exploratory')
            ax.grid(alpha=.23);ax.legend(fontsize=8,ncol=4,loc='best')
            fig.tight_layout()
            fig.savefig(out/f'{ds}_{metric}_linear_full.png',dpi=160)
            plt.close(fig)
    pd.DataFrame(front_rows,columns=['dataset','family','setting','time_ms','train','val','test']).to_csv(
        out/'global_pareto_points.csv',index=False)


def run(out='v135_results', datasets=('gauss_n5000_d96_k64','gauss_n1200_d128_k32'),
        seeds=(580001,), repeats=1, official_faiss=True,
        smoke=True, max_budget=3200., long_schedule='high',
        reheat_patience=10000, reheat_proposal_fraction=.55):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    datasets=list(datasets);seeds=list(seeds)
    if len(seeds)<1 or repeats<1:raise ValueError('Need seeds and repeats')
    EM=None;faiss_version=None
    if official_faiss:
        import faiss
        from faiss.contrib.e_means import NumpyEmeans as EM
        faiss_version=faiss.__version__
        if faiss_version!='1.16.0':raise RuntimeError(f'Pin official faiss-cpu==1.16.0, found {faiss_version}')
        faiss.omp_set_num_threads(1)
    iters = (1,2,3,5,8,10,15,20,40) if smoke else LLOYD_ITERS
    epochs = (1,2,5,10,20,40,80) if smoke else EM_EPOCHS
    methods=[(fam,int(x)) for fam in ('Lloyd','Elkan','MiniBatch') for x in iters]
    if official_faiss:
        methods += [(fam,int(x)) for fam in ('EM_auto','EM_quality','EM_throughput') for x in epochs]
    budgets=tuple(b for b in BUDGETS_MS if b<=max_budget)
    raw=[]; event_rows=[]
    # Warm up JIT and libraries OUTSIDE measured fit time.
    with threadpool_limits(limits=1):
        warm=np.random.default_rng(5).normal(size=(512,32)).astype(np.float32)
        init=[warm[:8].copy(),warm[8:16].copy()]
        fit_path(warm,init,[777,778],budgets=(1000.,),chunk=128,
                 greedy_sweeps=4,max_reheats=2,patience=2)
        for alg in ('lloyd','elkan'):
            KMeans(n_clusters=8,init=init[0],n_init=1,max_iter=3,algorithm=alg).fit(warm)
        MiniBatchKMeans(n_clusters=8,init=init[0],n_init=1,max_iter=3,batch_size=128).fit(warm)
        if EM is not None:
            obj=EM(32,8,nepochs=2,batch_law='auto',seed=777,capture_assignments=False)
            obj.train(warm,init_centroids=init[0])
        for dataset in datasets:
            for seed in seeds:
                X,V,T,k=make_data(dataset,seed)
                for rep in range(repeats):
                    centers=[];ss=[]
                    for start in range(2):
                        C0,_=kmeans_plusplus(X,n_clusters=k,random_state=seed*1009+start*991)
                        centers.append(np.ascontiguousarray(C0,np.float32))
                        ss.append(seed*193+start*31)
                    # Randomize method-family order to mitigate time-dependent effects.
                    tasks=[('CBI',None)]+methods
                    order=np.random.default_rng(seed*17+rep*911).permutation(len(tasks))
                    for ix in order:
                        fam,hp=tasks[int(ix)]
                        if fam=='CBI':
                            ev,snap,diag=fit_path(X,centers,ss,budgets=budgets,
                                    chunk=1024,greedy_sweeps=4,
                                    q_greedy=4,qmeta=24,qrepair=16,
                                    proposal_fraction=reheat_proposal_fraction,
                                    max_reheats=1000,patience=reheat_patience,
                                    long_schedule=long_schedule)
                            # Evaluation is strictly OFFLINE, not charged to fitted trajectory.
                            unique_scores={}
                            for item in snap:
                                if item['ready']:
                                    C=item['centers'];key=id(C)
                                    if key not in unique_scores:
                                        unique_scores[key]=(mse(X,C),mse(V,C),mse(T,C))
                                    tr,va,te=unique_scores[key]
                                    tm=item['time_ms'];stage=item['stage'];sel=diag['selected_start']
                                else:tr=va=te=tm=np.nan;stage='not_ready';sel=diag['selected_start']
                                raw.append(dict(dataset=dataset,seed=seed,repeat=rep,family='CBI',setting=item['budget_ms'],
                                    time_ms=tm,train=tr,val=va,test=te,ready=item['ready'],
                                    stage=stage,selected_start=sel))
                            # One representative event log per dataset for auditing a true single run.
                            if rep==0 and seed==seeds[0]:
                                for item in ev:
                                    event_rows.append(dict(dataset=dataset,seed=seed,elapsed_ms=item['time_ms'],
                                      stage=item['stage'],sweep=item['sweep'],heat=item['heat'],
                                      assigned_sse=item['assigned_sse'],selected_start=item['selected_start']))
                        else:
                            C_list=[];dur=[];trains=[]
                            for start in range(2):
                                C,ms=fit_baseline(fam,hp,X,centers[start],ss[start],EM)
                                C_list.append(C);dur.append(ms);trains.append(mse(X,C))
                            selected=int(np.argmin(trains))
                            C=C_list[selected]
                            raw.append(dict(dataset=dataset,seed=seed,repeat=rep,family=fam,setting=float(hp),
                                time_ms=float(sum(dur)),train=float(trains[selected]),val=mse(V,C),
                                test=mse(T,C),ready=True,stage='baseline_fit',selected_start=selected))
                pd.DataFrame(raw).to_csv(out/'raw_partial.csv',index=False)
                print('DONE',dataset,seed,'records',len(raw),flush=True)
    raw_df=pd.DataFrame(raw)
    assert not raw_df.duplicated(['dataset','seed','repeat','family','setting']).any()
    raw_df.to_csv(out/'raw.csv',index=False)
    pd.DataFrame(event_rows).to_csv(out/'single_trajectory_events.csv',index=False)
    # A seed, not a timing repeat, is the observational unit.
    ready=raw_df[raw_df.ready].copy()
    per_seed=ready.groupby(['dataset','seed','family','setting'],as_index=False).agg(
        time_ms=('time_ms','mean'),train=('train','mean'),val=('val','mean'),
        test=('test','mean'),n_repeats=('repeat','nunique'))
    per_seed.to_csv(out/'per_seed.csv',index=False)
    summary=per_seed.groupby(['dataset','family','setting'],as_index=False).agg(
        n_seeds=('seed','nunique'),time_ms=('time_ms','mean'),time_sd=('time_ms','std'),
        train=('train','mean'),val=('val','mean'),test=('test','mean'))
    summary.to_csv(out/'summary.csv',index=False)
    write_plots(summary,out,datasets,max_budget)
    sources={p.relative_to(Path(__file__).resolve().parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).resolve().parent.rglob('*.py')}
    meta=dict(v135_long_schedule=long_schedule,v135_reheat_patience=reheat_patience,
        v135_proposal_fraction=reheat_proposal_fraction,datasets=datasets,seeds=seeds,repeats=repeats,starts=2,
        official_faiss_version=faiss_version,official_faiss_ran=bool(official_faiss),
        baseline_iterations=iters,emeans_epochs=epochs,budgets=budgets,
        environment=platform.platform(),python=sys.version,
        sklearn_version=__import__('sklearn').__version__,numpy_version=np.__version__,
        threadpool_info=threadpool_info(),source_sha256=sources,
        selection='CBI: both INITIAL states computed with a single float32 BLAS matrix and fused statistics, compared by exact assigned Train SSE, ONE model continued. Baselines: fit two matched starts, choose lower TRAIN nearest-MSE; both fit times charged.',
        time='Internal CBI initial-state selection, all candidate generation, reheat & learner-side scoring included; shared kmeans++ init and offline output scoring excluded for all.',
        x_axis='Actual measured time for completed CBI state; for baselines sum both fitted starts. No fake 0.1ms points.',
        limitations='Exploratory unless model frozen and retested on unused seeds; CPU benchmarking noisy; EM uses only official Faiss 1.16.0. Floating point ranking uses float32, strict delta uses float64. Not claiming global optimum.')
    (out/'manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    print('COMPLETE',len(raw_df),'records',len(per_seed),'per-seed records',flush=True)
    return summary


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='v135_results')
    p.add_argument('--datasets',nargs='+',default=['gauss_n5000_d96_k64','gauss_n1200_d128_k32'])
    p.add_argument('--offset',type=int,default=580001)
    p.add_argument('--seeds',type=int,default=1)
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--no-faiss',action='store_true')
    p.add_argument('--full',action='store_true')
    p.add_argument('--max-budget',type=float,default=3200.)
    p.add_argument('--long-schedule',choices=['cyclic','high','cool'],default='high')
    p.add_argument('--reheat-patience',type=int,default=10000)
    p.add_argument('--proposal-fraction',type=float,default=.55)
    a=p.parse_args()
    run(a.out,a.datasets,range(a.offset,a.offset+a.seeds),a.repeats,
        official_faiss=not a.no_faiss,smoke=not a.full,max_budget=a.max_budget,
        long_schedule=a.long_schedule,reheat_patience=a.reheat_patience,
        reheat_proposal_fraction=a.proposal_fraction)
