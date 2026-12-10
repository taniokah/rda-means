"""Full matched-initialisation Hartigan ablation runner, v158.

All v157 official baselines and original RDA are re-run, alongside:
  Hartigan-controlled: native greedy only, same initial q4/CSR allK stage
  Hartigan-converged: same greedy kernel, up to convergence, no annealing
  Hartigan-fullK: dense exact all-centroid alternatives, no annealing

Per-fit start-up, native conversions, setup and index are included in elapsed.
N/A is deadline-related only when status TIMEOUT; MISSING_DEPENDENCY and
UNSUPPORTED_FORMAT are not wins. Train-only selection; independent seeds.
"""
from __future__ import annotations
import hashlib,json,platform,sys,time,traceback,os
from pathlib import Path
import numpy as np,pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
import rda_matched_init_v157 as v157
import rda_hartigan_v158 as h

STAGES={
 'smoke':(tuple(v157.rda_datasets.SMOKE),(950001,)),
 'pilot':(tuple(v157.rda_datasets.PILOT),tuple(range(950101,950104))),
 'confirm':(tuple(v157.rda_datasets.PILOT),tuple(range(950501,950531))),
 'scale':(tuple(v157.rda_datasets.SCALE),tuple(range(950901,950904))),
}
ALL_FAMILIES=('RDA',)+v157.FAMILIES+h.HARTIGAN

def evaluate(dataset,seed,budgets=v157.BUDGETS,strict_official=True):
    # The original v157 native official CPU baselines are fitted and timed here.
    orig,metadata=v157.evaluate(dataset,seed,budgets=budgets,strict_official=strict_official)
    X,V,T,k=v157.rda_datasets.make_data(dataset,seed)
    extra=pd.DataFrame(h.hartigan_rows(dataset,seed,X,V,T,k,budgets=budgets))
    result=pd.concat([orig,extra],ignore_index=True)
    keys=['dataset','seed','init','method','iterations','budget_ms']
    assert not result.duplicated(keys).any(), 'Duplicate checkpoints'
    assert (result[result.ready].time_ms<=result[result.ready].budget_ms+1e-8).all()
    assert result.loc[~result.ready,['train','val','test']].isna().all().all()
    assert (result.groupby(['dataset','seed','init']).init_sha256.nunique()==1).all()
    metadata['ablation']='RDA full vs greedy-only controlled/converged and fullK dense'
    metadata['all_family_names']=ALL_FAMILIES
    metadata['hartigan_warning']='dense controlled/converged q4 candidate limited; only fullK enumerates all K; CSR all K exact'
    metadata['seed_series']='same v157 pilot/holdout seeds, re-run in v158 isolated root'
    return result,metadata


def best_by_train(df):
    """One selected valid result per dataset/seed/init/deadline/method.
    Training MSE (not Validation/Test) is used in checkpoint selection.
    """
    keys=['dataset','seed','init','budget_ms','method']
    z=df[df.ready].sort_values(['train','time_ms','iterations'],kind='stable')
    return z.drop_duplicates(keys,keep='first').copy()


def compare(df):
    best=best_by_train(df)
    rows=[]
    keys=['dataset','seed','init','budget_ms']
    for vals,g in df.groupby(keys):
        sb=best
        match=(sb.dataset==vals[0])&(sb.seed==vals[1])&(sb.init==vals[2])&(sb.budget_ms==vals[3])
        s=sb[match]
        r=s[s.method=='RDA']
        for candidate in h.HARTIGAN:
            # Only CSR does not have the fullK variant.
            if g.method.eq(candidate).sum()==0:continue
            t=s[s.method==candidate]
            ur=g[g.method==candidate]
            if len(r)==0:state='RDA_TIMEOUT'
            elif len(t)==0:state='HARTIGAN_TIMEOUT'
            else:
                rr=r.iloc[0];hh=t.iloc[0]
                better=all(rr[z]<hh[z] for z in ('train','val','test'))
                quicker=rr.time_ms<hh.time_ms
                if better and quicker:state='RDA_STRICT_WIN'
                elif better:state='RDA_QUALITY_WIN'
                else:state='NO_RDA_QUALITY_WIN'
            rows.append(dict(zip(keys,vals),baseline=candidate,outcome=state,
                rda_train=r.iloc[0].train if len(r) else np.nan,
                rda_test=r.iloc[0].test if len(r) else np.nan,
                hartigan_train=t.iloc[0].train if len(t) else np.nan,
                hartigan_test=t.iloc[0].test if len(t) else np.nan,
                rda_time_ms=r.iloc[0].time_ms if len(r) else np.nan,
                hartigan_time_ms=t.iloc[0].time_ms if len(t) else np.nan))
    return pd.DataFrame(rows)


def run(stage='smoke',root='results_v158',datasets=None,seeds=None,max_budget_ms=None,strict_official=True):
    if stage not in STAGES:raise ValueError(stage)
    base_ds,base_seeds=STAGES[stage]
    datasets=tuple(datasets or base_ds);seeds=tuple(seeds or base_seeds)
    budget_cap=float(max_budget_ms or (2000. if stage=='smoke' else 60000.))
    budgets=tuple(b for b in v157.BUDGETS if b<=budget_cap)
    if not budgets:raise ValueError('budget list empty')
    out=Path(root);sub=out/stage;sub.mkdir(parents=True,exist_ok=True)
    sources=['rda_hartigan_v158.py','rda_hartigan_runner_v158.py',
             'rda_matched_init_v157.py','rda_v154_init_shared.py',
             'cbi_random_init_v150.py','v148_full64.py','index_hartigan.py']
    hashes={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in sources}
    spec=dict(stage=stage,datasets=datasets,seeds=seeds,budgets=budgets,inits=v157.INITS,
              source_sha256=hashes,init_included=True,all_families=ALL_FAMILIES,
              common_centroid_fn='v157.shared_centers',threads=int(os.environ.get('RDA_THREADS','1')),
              full_rda_unchanged=True,independent_baseline_fit=True,
              init_only_non_official=True,
              hartigan_variants={'controlled':'4 dense / 3 sparse sweeps; no anneal',
                'converged':'100 max sweeps; dense q4 / sparse allK; no anneal',
                'fullK':'dense exact all-K alternatives; no anneal'},
              execution='RDA-v157 + all official fits plus same-kernel Hartigan runs',
              python=sys.version.split()[0],numpy=np.__version__)
    p=sub/'spec.json'
    if p.exists() and json.loads(p.read_text())!=json.loads(json.dumps(spec)):
        raise RuntimeError('Incompatible existing output directory; use a new root')
    p.write_text(json.dumps(spec,ensure_ascii=False,indent=2))
    with threadpool_limits(limits=int(os.environ.get('RDA_THREADS','1'))):
        print('WARMUP/VALIDATE (off-timer)',flush=True)
        assert v157.rda_sparse.validate_exact_sparse()
        h.warmup()
        X,_,_,k=v157.rda_datasets.make_data('digits_k16',949000)
        v157.fit_rda(X,k,949000,'random',(120.,))
        for ds in datasets:
            for seed in seeds:
                fn=sub/'raw'/ds/f'{seed}.csv';meta=fn.with_suffix('.json')
                if fn.exists() and meta.exists():
                    print('SKIP',ds,seed,flush=True);continue
                fn.parent.mkdir(parents=True,exist_ok=True)
                print('RUN',ds,seed,flush=True)
                try:
                    df,info=evaluate(ds,seed,budgets=budgets,strict_official=strict_official)
                    temp=fn.with_suffix('.csv.tmp');df.to_csv(temp,index=False);temp.replace(fn)
                    info['spec_sha256']=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
                    temp=meta.with_suffix('.json.tmp');temp.write_text(json.dumps(info,indent=2));temp.replace(meta)
                except Exception:
                    (sub/'errors').mkdir(exist_ok=True)
                    (sub/'errors'/f'{ds}_{seed}.txt').write_text(traceback.format_exc())
                    raise
    files=sorted((sub/'raw').rglob('*.csv'))
    if files:
        df=pd.concat((pd.read_csv(f) for f in files),ignore_index=True)
        df.to_csv(sub/'all_results.csv',index=False)
        best_by_train(df).to_csv(sub/'train_only_best.csv',index=False)
        compare(df).to_csv(sub/'hartigan_comparison.csv',index=False)
        v157.pairwise_outcomes(df[df.method.isin(('RDA',)+v157.FAMILIES)]).to_csv(sub/'v157_family_comparison.csv',index=False)
    print('COMPLETED',len(files),'/',len(datasets)*len(seeds),flush=True)
    return sub
