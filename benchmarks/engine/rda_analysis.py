"""Train-only pilot selection, immutable holdout plan, deadline and Pareto evaluation."""
from __future__ import annotations
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd

FAMILIES=('Lloyd','Elkan','MiniBatch','MiniBatchPlus','Emeans','SparseKmeans_Lloyd','SparseKmeans_Elkan')

def _all(root,stage):
    root=Path(root);raw=sorted((root/stage/'raw').rglob('*.csv'))
    if not raw:raise RuntimeError('No completed jobs in '+str(root/stage))
    return pd.concat([pd.read_csv(p) for p in raw],ignore_index=True),raw

def freeze_plan(root):
    root=Path(root)
    if not (root/'pilot_complete.json').exists():raise RuntimeError('Pilot not completed')
    spec=json.loads((root/'pilot_complete.json').read_text())
    if spec.get('official_required') is not True:raise RuntimeError('Cannot freeze plan without all official dependencies')
    df,paths=_all(root,'pilot')
    ds=spec['datasets'];seeds=list(range(spec['seed0'],spec['seed0']+spec['nseed']))
    observed=set(zip(df.dataset,df.seed))
    required={(d,s) for d in ds for s in seeds}
    if not required<=observed:raise RuntimeError('Incomplete pilot, missing: '+str(required-observed)[:300])
    chosen={}
    for name in ds:
        chosen[name]={}
        for b in spec['checkpoints']:
            bd=df[(df.dataset==name)&(df.budget_ms==b)]
            sel={}
            for fam in FAMILIES:
                famdf=bd[bd.family==fam]
                if famdf.empty:continue
                candidates=[]
                for method,group in famdf.groupby('method'):
                    if len(group)==len(seeds) and (group.status=='COMPLETE').all():
                        candidates.append((float(group.train.mean()),float(group.time_ms.mean()),method))
                # Selection based only on Train MSE and full-deadline coverage.
                if candidates:
                    sel[fam]=sorted(candidates)[0][2]
                else:
                    # The baseline is N/A at this deadline. Freeze the fastest
                    # configuration that CAN finish somewhere in this Pilot (all
                    # seeds), so Confirm can record DEADLINE_WIN rather than
                    # silently dropping the method from the comparison.
                    later=df[(df.dataset==name)&(df.family==fam)&
                             (df.status=='COMPLETE')]
                    early=[]
                    for method,gg in later.groupby('method'):
                        first=gg.groupby('seed').time_ms.min()
                        if len(first)==len(seeds):
                            early.append((float(first.mean()),method))
                    sel[fam]=sorted(early)[0][1] if early else None

            chosen[name][str(float(b))]=sel
    hashes={str(p.relative_to(root)):
        hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    plan=dict(pilot_grid=spec['grid'],datasets=ds,pilot_seeds=seeds,
              budgets_ms=spec['checkpoints'],selected=chosen,
              criterion='mean TRAIN MSE for full-completion at each budget; otherwise fastest pilot completion over all seeds to preserve deadline-win comparisons',
              pilot_files_sha256=hashes,official_required=True,
              model_selection_uses_validation_or_test=False)
    out=root/'frozen_plan.json'
    if out.exists():
        if json.loads(out.read_text())!=json.loads(json.dumps(plan)):raise RuntimeError('Plan changed; use a new root')
    else:out.write_text(json.dumps(plan,indent=2,ensure_ascii=False))
    print('PLAN FROZEN',len(ds),'datasets',len(spec['checkpoints']),'checkpoints',len(hashes),'pilot CSV')
    return out

def _pareto(x,y):
    if len(x)==0:return []
    order=np.argsort(x)
    best=float('inf');sel=[]
    for pos in order:
        if y[pos]<best-1e-12:
            sel.append(int(pos));best=y[pos]
    return sel

def analyze(root):
    root=Path(root)
    plan=json.loads((root/'frozen_plan.json').read_text())
    df,paths=_all(root,'confirm')
    expected={(d,s) for d in plan['datasets'] for s in range(946001,946031)}
    if not expected<=set(zip(df.dataset,df.seed)):
        print('WARNING: confirm incomplete; analysis is provisional')
    rows=[]
    for (name,seed,b),g in df.groupby(['dataset','seed','budget_ms']):
        rr=g[g.family=='RDA'];
        if len(rr)!=1:continue
        R=rr.iloc[0]
        for fam,meth in plan['selected'].get(name,{}).get(str(float(b)),{}).items():
            if meth is None:continue
            zz=g[g.method==meth]
            if len(zz)!=1:raise RuntimeError('Frozen baseline absent: '+str((name,seed,b,meth)))
            B=zz.iloc[0]
            rready=R.status=='COMPLETE';bready=B.status=='COMPLETE'
            if rready and not bready and B.status=='TIMEOUT':decision='DEADLINE_WIN'
            elif bready and not rready and R.status=='TIMEOUT':decision='DEADLINE_LOSS'
            elif rready and bready:
                quality=all(R[z]<B[z] for z in ('train','val','test'))
                faster=R.time_ms<B.time_ms
                decision='STRICT_WIN' if quality and faster else ('QUALITY_WIN_ONLY' if quality else 'NO_WIN')
            else:decision='NOT_COMPARABLE'
            row=dict(dataset=name,seed=seed,budget_ms=b,baseline=fam,baseline_method=meth,
                     result=decision,rda_time_ms=R.time_ms,baseline_time_ms=B.time_ms,
                     rda_train=R.train,baseline_train=B.train,
                     rda_val=R.val,baseline_val=B.val,
                     rda_test=R.test,baseline_test=B.test)
            rows.append(row)
    result=pd.DataFrame(rows)
    out=root/'analysis';out.mkdir(exist_ok=True,parents=True)
    result.to_csv(out/'confirm_frozen_comparison.csv',index=False)
    result.groupby(['baseline','budget_ms','result']).size().to_csv(out/'win_counts.csv')
    # Pareto participation for ALL completed models, across measured time and Test MSE.
    par=[]
    for (name,seed),g in df.groupby(['dataset','seed']):
        z=g[(g.status=='COMPLETE')&(g.time_ms.notna())].drop_duplicates(['method','time_ms','test'])
        if z.empty:continue
        ids=_pareto(z.time_ms.to_numpy(float),z.test.to_numpy(float))
        fron=z.iloc[ids]
        par.append(dict(dataset=name,seed=seed,
            rda_on_frontier=bool((fron.family=='RDA').any()),frontier_points=len(fron)))
    pd.DataFrame(par).to_csv(out/'pareto_participation.csv',index=False)
    # Multiple-comparison-controlled paired one-sided tests on frozen settings.
    # Test/Validation never influence method choice; these p-values are confirm only.
    from scipy.stats import ttest_rel
    tests=[]
    for (dataset,budget,baseline),g in result.groupby(['dataset','budget_ms','baseline']):
        for metric in ('train','val','test'):
            a=g['rda_'+metric].to_numpy(float)
            z=g['baseline_'+metric].to_numpy(float)
            m=np.isfinite(a)&np.isfinite(z)
            if m.sum()>=3:
                p=float(ttest_rel(a[m],z[m],alternative='less').pvalue)
                if not np.isfinite(p):p=1.
                dif=float(np.mean(a[m]-z[m]))
            else:p=float('nan');dif=float('nan')
            tests.append(dict(dataset=dataset,budget_ms=budget,baseline=baseline,
                              metric=metric,n_pairs=int(m.sum()),mean_RDA_minus_baseline=dif,p_raw=p))
    tt=pd.DataFrame(tests)
    valid=tt.p_raw.notna()
    ids=np.flatnonzero(valid.to_numpy())
    if len(ids):
        sorted_ids=ids[np.argsort(tt.loc[valid,'p_raw'].to_numpy())]
        adjusted=np.full(len(tt),np.nan)
        prev=0.
        for j,i in enumerate(sorted_ids):
            prev=max(prev,min(1.,(len(sorted_ids)-j)*float(tt.iloc[i].p_raw)))
            adjusted[i]=prev
        tt['p_holm']=adjusted
    else:tt['p_holm']=np.nan
    tt.to_csv(out/'paired_ttests_holm.csv',index=False)
    # Time–Test MSE Pareto plots, measured points only, no model-based interpolation.
    try:
        import matplotlib.pyplot as plt
        figdir=out/'figures';figdir.mkdir(exist_ok=True,parents=True)
        for name,sub in df.groupby('dataset'):
            z=sub[(sub.status=='COMPLETE') & (sub.time_ms.notna())].drop_duplicates(['seed','method','time_ms','test'])
            if z.empty:continue
            fig,ax=plt.subplots(figsize=(7.5,5.2))
            for family,g in z.groupby('family'):
                ax.scatter(g.time_ms,g.test,s=14,alpha=.60,label=family)
            ax.set_xscale('log');ax.set_xlabel('Measured fit time including initialization (ms)')
            ax.set_ylabel('Test nearest-centroid MSE (lower is better)')
            ax.set_title(name+' | 30-seed Pareto data')
            ax.legend(fontsize=7,loc='best');ax.grid(alpha=.2)
            fig.tight_layout()
            fig.savefig(figdir/(name+'_time_test.png'),dpi=160)
            plt.close(fig)
    except Exception as exc:
        print('WARNING: figures could not be generated:',repr(exc))
    print(result.groupby(['baseline','budget_ms','result']).size().to_string())
    print('Paired comparisons:',len(tt),'Holm-adjusted, raw:',int(valid.sum()))
    return result
