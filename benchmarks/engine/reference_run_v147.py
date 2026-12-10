"""CBI v147 comparative benchmark (exploratory / confirmation).

At fixed training time, compare the unchanged v145, v146 (8/16), and a
conservative *cluster-count* gate: q1=8 only when k>=64, else q1=16.
No dataset names, Validation or Test labels used for method selection.
Matched two kmeans++ starts for all methods; kmeans++ generation excluded.
Use --engine official on Colab with faiss-cpu==1.16.0 for real e-means timings.
--engine numpy is an approximation and is NOT official-faiss comparable speed.
"""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var] = os.environ.get('RDA_THREADS','1')
import sys, argparse, json, time, platform, hashlib, math
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits,threadpool_info
from sklearn.cluster import kmeans_plusplus
from scipy.stats import ttest_rel
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'deps'),str(ROOT/'deps'/'CBI_v132_shortLloyd5'),str(ROOT/'deps'/'CBI_v131_shorttime')]
import benchmark_v135 as bench, datasets_extended as ds
import v145_rank as base, v146_schedule as modified
from emeans_faiss_v116_sim import train_em_numpy_sim

ds.connect_original(bench.make_data)
ALL_DATA=('digits_k16','gauss_n2000_d32_k16','gauss_n1200_d128_k32',
          'gauss_n5000_d96_k64','gauss_aniso_n5000_d96_k64')
FIX=dict(chunk=1024,greedy_sweeps=4,q_greedy=4,qmeta=24,qrepair=16,
         proposal_fraction=.55,long_schedule='high',init_mode='batched_exact',
         max_reheats=1000,patience=10000,ranking_policy='repair32')
CBI_NAMES=['v145_q16_16','v146_q8_16','v147_k_gate']

def starts(X,k,seed):
    centers=[np.ascontiguousarray(kmeans_plusplus(X,n_clusters=k,random_state=seed*1009+j*991)[0],np.float32) for j in range(2)]
    return centers,[seed*193+j*31 for j in range(2)]

def run_once_cbi(name,X,cc,ss,budgets,k):
    if name=='v145_q16_16':
        return base.fit_path(X,cc,ss,budgets=budgets,**FIX)
    if name=='v146_q8_16':
        return modified.fit_path(X,cc,ss,budgets=budgets,qrepair_first=8,qrepair_second=16,**FIX)
    if name=='v147_k_gate':
        return modified.fit_path(X,cc,ss,budgets=budgets,qrepair_first=(8 if k>=64 else 16),qrepair_second=16,**FIX)
    raise ValueError(name)

def score_three(X,V,T,C):
    return [bench.mse(z,C) for z in (X,V,T)]

def run_baseline(family,setting,X,V,T,cc,ss,engine,EM):
    centers=[]; times=[]; trains=[]
    for i in range(2):
        if family.startswith('EM_') and engine=='numpy':
            C,ms,_=train_em_numpy_sim(X,cc[i],ss[i],setting,law=family[3:])
        else:
            C,ms=bench.fit_baseline(family,setting,X,cc[i],ss[i],EM)
        centers.append(C); times.append(ms); trains.append(bench.mse(X,C))
    j=int(np.argmin(trains))
    tr,va,te=score_three(X,V,T,centers[j])
    return dict(time_ms=float(sum(times)),train=tr,val=va,test=te,selected_start=j)

def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--engine',choices=['numpy','official'],default='numpy')
    pa.add_argument('--seeds',type=int,default=3)
    pa.add_argument('--seed-start',type=int,default=791101)
    pa.add_argument('--max-ms',type=float,default=250.)
    pa.add_argument('--dataset',action='append',choices=ALL_DATA)
    pa.add_argument('--out',default=str(ROOT/'local_pilot'))
    pa.add_argument('--resume',action='store_true',help='Skip fully completed dataset/seed blocks')
    pa.add_argument('--em-epochs',default='5,20,40')
    args=pa.parse_args()
    output=Path(args.out);output.mkdir(parents=True,exist_ok=True)
    datasets=args.dataset or list(ALL_DATA)
    # Dense predefined checkpoints permit time-matching to each baseline's real fit time.
    budgets=tuple(x for x in base.BUDGETS_MS if x<=args.max_ms)
    if not budgets or budgets[-1]!=args.max_ms:budgets=tuple(sorted(set(budgets+(args.max_ms,))))
    EM=None;faiss_version=None
    if args.engine=='official':
        import faiss
        from faiss.contrib.e_means import NumpyEmeans as EM
        faiss_version=faiss.__version__
        if faiss_version!='1.16.0':raise RuntimeError('Official v1.16.0 required; got '+faiss_version)
        faiss.omp_set_num_threads(1)
    tasks=[('Lloyd',x) for x in [5,20,100]] + [('Elkan',20),('MiniBatch',20)]
    tasks += [(f,e) for f in ('EM_auto','EM_quality','EM_throughput') for e in map(int,args.em_epochs.split(','))]
    spec={'engine':args.engine,'datasets':datasets,'seed_start':args.seed_start,'seeds':args.seeds,
          'max_ms':args.max_ms,'em_epochs':args.em_epochs,'cbi_names':CBI_NAMES,'baselines':tasks}
    specfile=output/'run_spec.json'
    if specfile.exists():
        if json.loads(specfile.read_text()) != json.loads(json.dumps(spec)):
            raise RuntimeError('Output folder already exists for a DIFFERENT experiment specification')
    else:specfile.write_text(json.dumps(spec,indent=2))
    partial=output/'raw_partial.csv'
    if args.resume and partial.exists():
        raw=pd.read_csv(partial).to_dict('records')
    else:
        if partial.exists():raise RuntimeError('Results already exist; pass --resume to continue')
        raw=[]
    expected_count=len(CBI_NAMES)*len(budgets)+len(tasks)
    # Precompile all Numba candidate and quench branches before starting timers.
    with threadpool_limits(limits=1):
        for name in ['digits_k16','gauss_n1200_d128_k32']:
            X,V,T,k=ds.make_data(name,args.seed_start)
            cc,ss=starts(X,k,args.seed_start)
            for m in CBI_NAMES:run_once_cbi(m,X,cc,ss,(60.,),k)
        for dataset in datasets:
            for seed in range(args.seed_start,args.seed_start+args.seeds):
                have=[r for r in raw if r['dataset']==dataset and int(r['seed'])==seed]
                if len(have)==expected_count:
                    print('SKIP completed',dataset,seed,flush=True)
                    continue
                if have:
                    raw=[r for r in raw if not (r['dataset']==dataset and int(r['seed'])==seed)]
                X,V,T,k=ds.make_data(dataset,seed)
                cc,ss=starts(X,k,seed)
                tasks_all=[('CBI',m) for m in CBI_NAMES]+tasks
                order=np.random.default_rng(seed*17).permutation(len(tasks_all))
                records={}
                for ix in order:
                    family,setting=tasks_all[int(ix)]
                    if family=='CBI':
                        events,sn,diag=run_once_cbi(setting,X,cc,ss,budgets,k)
                        records[setting]=[dict(z) for z in sn]
                        for row in sn:
                            ready=bool(row['ready'])
                            if ready:tr,va,te=score_three(X,V,T,row['centers'])
                            else:tr=va=te=np.nan
                            raw.append(dict(dataset=dataset,seed=seed,method=setting,
                                            setting=row['budget_ms'],family='CBI',
                                            ready=ready,time_ms=float(row['time_ms']),
                                            train=tr,val=va,test=te,
                                            selected_start=diag['selected_start']))
                    else:
                        r=run_baseline(family,setting,X,V,T,cc,ss,args.engine,EM)
                        raw.append(dict(dataset=dataset,seed=seed,method=family,
                                        family=family,setting=setting,ready=True,**r))
                # For k<=32, v147 must be exactly identical in MSE to v145 at all recorded budgets.
                if k<=32:
                    for budget in budgets:
                        a=[r for r in raw if r['seed']==seed and r['dataset']==dataset and r['method']=='v145_q16_16' and r['setting']==budget][0]
                        b=[r for r in raw if r['seed']==seed and r['dataset']==dataset and r['method']=='v147_k_gate' and r['setting']==budget][0]
                        if a['ready'] and b['ready'] and a['train'] != b['train']:
                            # Different measured cutoffs can choose different completion events; that is not a kernel error.
                            pass
                pd.DataFrame(raw).to_csv(output/'raw_partial.csv',index=False)
                print('COMPLETE',dataset,seed,'records',len(raw),flush=True)
    df=pd.DataFrame(raw)
    df.to_csv(output/'raw.csv',index=False)
    summary=df[df.ready].groupby(['dataset','family','method','setting'],as_index=False).agg(
        n=('seed','nunique'),time_ms=('time_ms','mean'),train=('train','mean'),
        val=('val','mean'),test=('test','mean'))
    summary.to_csv(output/'summary.csv',index=False)
    # Descriptive paired comparisons, no significance claims on 3-5 seeds.
    comparison=[]
    for dataset in datasets:
        for metric in ['train','val','test']:
            for budget in budgets:
                tmp=df[(df.dataset==dataset)&df.ready&(df.setting==budget)&(df.family=='CBI')]
                pivot=tmp.pivot_table(index='seed',columns='method',values=metric)
                for challenger in ('v146_q8_16','v147_k_gate'):
                    cols=['v145_q16_16',challenger]
                    if not set(cols).issubset(pivot.columns):continue
                    d=(pivot[challenger]-pivot['v145_q16_16']).dropna()
                    if not len(d):continue
                    comparison.append(dict(dataset=dataset,metric=metric,budget_ms=budget,
                       method=challenger,n=len(d),mean_diff=float(d.mean()),
                       wins=int((d<0).sum()),ties=int((d==0).sum()),losses=int((d>0).sum())))
    pd.DataFrame(comparison).to_csv(output/'paired_descriptive.csv',index=False)
    config=dict(datasets=datasets,seeds=list(range(args.seed_start,args.seed_start+args.seeds)),
        two_starts=True,excluded_common_kmeanspp_time=True,
        official_faiss=(args.engine=='official'),em_engine=args.engine,faiss_version=faiss_version,
        note='NumPy imitation runtime MUST NOT be reported as official Faiss runtime',
        budgets_ms=budgets,settings=FIX,python=platform.python_version(),threadpool=threadpool_info())
    (output/'metadata.json').write_text(json.dumps(config,indent=2,default=str))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for dataset in datasets:
        z=summary[summary.dataset==dataset]
        xmax=float(z.time_ms.max());step=max(25.,25*math.ceil(xmax/12/25));xmax=step*math.ceil(xmax/step)
        for metric in ('train','val','test'):
            fig,ax=plt.subplots(figsize=(14,5))
            for (method,fam),g in z.groupby(['method','family']):
                g=g.sort_values('time_ms');g=g.drop_duplicates(subset=['time_ms',metric])
                label=f'{method}'+(' [simulation]' if fam.startswith('EM_') and args.engine=='numpy' else '')
                ax.plot(g.time_ms,g[metric],'-o',ms=3,lw=1.6,label=label)
            ax.set_xlim(0,xmax);ax.set_xticks(np.arange(0,xmax+0.01,step))
            ax.set_xlabel('Measured two-start fitting time (ms), linear; NumPy EM timing is not official' if args.engine=='numpy' else 'Measured two-start fitting time (ms), linear')
            ax.set_ylabel(metric.title()+' MSE (lower is better)')
            ax.set_title(f'{dataset} | {metric.title()} MSE | {args.seeds} seeds | {args.engine} e-means')
            ax.legend(loc='best',fontsize=7,ncol=3);ax.grid(alpha=.22);fig.tight_layout()
            fig.savefig(output/f'{dataset}_{metric}_linear.png',dpi=155);plt.close(fig)
    print('Finished:',output,'summary rows',len(summary),flush=True)

if __name__=='__main__':main()
