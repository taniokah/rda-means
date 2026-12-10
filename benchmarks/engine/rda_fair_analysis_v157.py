"""RDA v157 train-only pilot freezing and held-out descriptive analysis.

No model choice uses Validation or Test. Initializer-only solutions count as
separate, valid but NOT official solver fits. Random and k-means++ are kept apart.
"""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

FAMILIES=('Lloyd','Elkan','MiniBatchKMeans','e-means','SparseKmeans-Lloyd','SparseKmeans-Elkan')

def _all(root,stage):
    p=Path(root)/stage/'all_results.csv'
    if not p.exists():raise FileNotFoundError(p)
    return pd.read_csv(p)

def _sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def freeze(root):
    root=Path(root);raw=_all(root,'pilot')
    specfile=root/'pilot'/'spec.json';spec=json.loads(specfile.read_text())
    if spec['stage']!='pilot':raise ValueError('Expected pilot spec')
    expected=set((str(d),int(s)) for d in spec['datasets'] for s in spec['seeds'])
    present=set((str(d),int(s)) for d,s in raw[['dataset','seed']].drop_duplicates().itertuples(index=False,name=None))
    if expected!=present:raise RuntimeError(f'Pilot incomplete: missing={expected-present}, extra={present-expected}')
    if set(raw.init.unique())!={'random','kmeans++'}:raise RuntimeError('Missing init series')
    out=[]
    # one setting per (dataset, initialization, budget, algorithm family), held
    # CONSTANT for all 30 independent confirm seeds.
    for (dataset,init,budget,family),g in raw[raw.method!='RDA'].groupby(['dataset','init','budget_ms','method']):
        contenders=[]
        for n,z in g.groupby('iterations'):
            if len(z)!=len(spec['seeds']):continue
            if z.status.eq('COMPLETE').all():
                contenders.append((float(z.train.mean()),float(z.time_ms.mean()),int(n)))
        if contenders:
            _,mean_t,choice=min(contenders)
            status='FROZEN';selected=int(choice)
        elif g.status.eq('UNSUPPORTED_FORMAT').all():
            status='UNSUPPORTED_FORMAT';selected=None
        elif g.status.eq('MISSING_DEPENDENCY').all():
            raise RuntimeError('Pilot official comparison missing; do not freeze')
        else:
            status='NO_ALWAYS_READY_CONFIG';selected=None
        out.append(dict(dataset=dataset,init=init,budget_ms=float(budget),method=family,
                        iterations=selected,freeze_status=status,
                        pilot_mean_train=min(contenders)[0] if contenders else np.nan))
    plan=pd.DataFrame(out).sort_values(['dataset','init','budget_ms','method'])
    plan_path=root/'frozen_plan_v157.csv'
    plan.to_csv(plan_path,index=False)
    manifest=dict(protocol=spec.get('checkpoint_protocol'),pilot_spec_sha256=_sha(specfile),
                  pilot_results_sha256=_sha(root/'pilot'/'all_results.csv'),
                  frozen_plan_sha256=_sha(plan_path),
                  n_datasets=len(spec['datasets']),n_seeds=len(spec['seeds']),
                  note='Only Train MSE, completed within deadline, across all pilot seeds used for choice')
    (root/'frozen_manifest_v157.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    return plan

def holdout(root):
    root=Path(root)
    planfile=root/'frozen_plan_v157.csv'
    if not planfile.exists():raise RuntimeError('Freeze pilot first')
    p=pd.read_csv(planfile)
    df=_all(root,'confirm')
    spec=json.loads((root/'pilot'/'spec.json').read_text())
    # Confirm runs in a DIFFERENT output root from pilot to prevent accidental
    # spec collisions; accept separate dataset lists but verify no seed overlap.
    if set(df.seed.unique()) & set(spec['seeds']):
        raise RuntimeError('Pilot and confirm seed overlap')
    paired=[]
    for (ds,seed,init,b),g in df.groupby(['dataset','seed','init','budget_ms']):
        rda=g[(g.method=='RDA')&(g.status=='COMPLETE')].sort_values(['train','time_ms'])
        r=rda.iloc[0] if len(rda) else None
        pp=p[(p.dataset==ds)&(p.init==init)&(p.budget_ms==b)]
        for _,f in pp.iterrows():
            z=g[g.method==f.method]
            if pd.notna(f.iterations):z=z[z.iterations==int(f.iterations)]
            if pd.notna(f.iterations) and len(z)!=1:raise RuntimeError(('Frozen config missing',ds,seed,init,b,f.method))
            if pd.isna(f.iterations):
                state='UNSUPPORTED_FORMAT' if f.freeze_status=='UNSUPPORTED_FORMAT' else 'NO_FROZEN_CONFIG'
                s=None
            else:
                s=z.iloc[0] if z.iloc[0].status=='COMPLETE' else None
                if s is not None:
                    if r is None:state='RDA_TIMEOUT_LOSS'
                    else:
                        allq=all(float(r[q])<float(s[q]) for q in ('train','val','test'))
                        faster=float(r.time_ms)<float(s.time_ms)
                        state='STRICT_WIN' if allq and faster else 'QUALITY_WIN' if allq else 'NO_QUALITY_WIN'
                elif z.iloc[0].status=='TIMEOUT' and r is not None:state='DEADLINE_WIN'
                else:state='BOTH_TIMEOUT' if r is None and z.iloc[0].status=='TIMEOUT' else str(z.iloc[0].status)
            paired.append(dict(dataset=ds,seed=int(seed),init=init,budget_ms=b,baseline=f.method,
                baseline_iters=f.iterations,outcome=state,
                rda_time=r.time_ms if r is not None else np.nan,
                baseline_time=s.time_ms if s is not None else np.nan,
                rda_test=r.test if r is not None else np.nan,
                baseline_test=s.test if s is not None else np.nan))
    ans=pd.DataFrame(paired)
    (root/'confirm').mkdir(exist_ok=True,parents=True)
    ans.to_csv(root/'confirm'/'frozen_paired_v157.csv',index=False)
    return ans
