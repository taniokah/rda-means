"""Pilot training-only plan and held-out, familywise-corrected journal analysis.

No validation/test value is inspected while choosing the comparison configuration.
The official comparison is between PRE-SPECIFIED methods, not post-hoc oracle tuning.
"""
from __future__ import annotations
import json, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import ttest_1samp,t
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BUDGETS=(5.,50.,500.,1000.,2000.)

def _sha(s):return hashlib.sha256(s).hexdigest()

def freeze_plan(root:Path,pilot='pilot'):
 pilotdir=root/pilot
 status=json.loads((pilotdir/'status.json').read_text())
 if not status['complete']:raise RuntimeError('Cannot freeze plan from incomplete pilot: '+str(status['missing'][:10]))
 spec=json.loads((pilotdir/'run_spec.json').read_text())
 if spec['seeds']<3:raise RuntimeError('Pilot needs >=3 seeds')
 raw=pd.read_csv(pilotdir/'raw_all.csv')
 plans=[]
 for dsname in spec['datasets']:
  for budget in BUDGETS:
   r=raw[(raw.dataset==dsname)&(raw.budget_ms==budget)&(raw.ready)]
   for target,family in (('CBI','CBI'),('Lloyd','Lloyd'),('OfficialEmeans','Emeans')):
    sub=r[r.family==family]
    # Only candidate methods valid in all pilot seeds (same paired sample).
    z=(sub.groupby('method').agg(n=('seed','nunique'),avg_train=('train','mean'),avg_time_ms=('time_ms','mean'))
       .reset_index())
    z=z[z.n==spec['seeds']]
    if len(z):
     z=z.sort_values(['avg_train','avg_time_ms','method'],kind='stable')
     winner=z.iloc[0]
     plans.append(dict(dataset=dsname,budget_ms=budget,target=target,method=str(winner.method),
                       pilot_train_mse=float(winner.avg_train),pilot_time_ms=float(winner.avg_time_ms)))
    else:plans.append(dict(dataset=dsname,budget_ms=budget,target=target,method=None,
                           pilot_train_mse=None,pilot_time_ms=None))
 plan=dict(protocol='CBI Journal v152; frozen on pilot Train MSE only',
           source_stage=pilot,source_spec_sha256=_sha((pilotdir/'run_spec.json').read_bytes()),
           source_raw_sha256=_sha((pilotdir/'raw_all.csv').read_bytes()),
           datasets=spec['datasets'],budget_ms=list(BUDGETS),pilot_seed_start=spec['seed_start'],
           pilot_nseed=spec['seeds'],grid=spec['grid'],
           selection_policy='lowest mean Train MSE on all pilot seeds, with mean elapsed time as tie-break',
           uses_validation_or_test_for_selection=False,comparisons=plans)
 out=root/'frozen_plan.json'
 if out.exists():
  existing=json.loads(out.read_text())
  if existing!=plan:raise RuntimeError('FROZEN PLAN already exists and differs! Refusing overwrite: '+str(out))
 else:out.write_text(json.dumps(plan,indent=2,ensure_ascii=False))
 print('Frozen pilot Train-only plan:',out)
 return out

def _mean_ci(d):
 n=len(d)
 if n<2:return float(np.mean(d)) if n else np.nan,np.nan,np.nan
 md=float(np.mean(d));se=float(np.std(d,ddof=1)/np.sqrt(n))
 m=t.ppf(.975,n-1)*se
 return md,md-m,md+m

def _paired_one_sided(diff):
 # Positive diff = baseline - CBI, so larger than 0 favors CBI.
 if len(diff)<2:return np.nan
 if np.std(diff,ddof=1)<1e-15:
  return 0. if np.mean(diff)>0 else 1.
 return float(ttest_1samp(diff,popmean=0.,alternative='greater').pvalue)

def analyze(root:Path,stage='confirm'):
 folder=root/stage
 status=json.loads((folder/'status.json').read_text())
 if not status['complete']:raise RuntimeError(f'{stage} is incomplete; no confirm statistics or claims!')
 spec=json.loads((folder/'run_spec.json').read_text());df=pd.read_csv(folder/'raw_all.csv')
 planpath=root/'frozen_plan.json'
 if not planpath.exists():raise RuntimeError('Missing frozen pilot comparison plan')
 plan=json.loads(planpath.read_text())
 if spec['grid']!=plan['grid'] or not set(spec['datasets']).issubset(plan['datasets']):
  raise AssertionError('Confirmation grid/datasets must match frozen pilot')
 if spec['seed_start']<=plan['pilot_seed_start']+plan['pilot_nseed']-1 and spec['seed_start']+spec['seeds']-1>=plan['pilot_seed_start']:
  raise AssertionError('Pilot and confirmation seed ranges overlap')
 cmp=pd.DataFrame(plan['comparisons'])
 pairs=[];hyp=[]
 for dsname in spec['datasets']:
  for budget in BUDGETS:
   pl=cmp[(cmp.dataset==dsname)&(cmp.budget_ms==budget)]
   lookup=dict(zip(pl.target,pl.method))
   cbi=lookup.get('CBI')
   for fam in ('Lloyd','OfficialEmeans'):
    other=lookup.get(fam)
    if not isinstance(cbi,str) or not isinstance(other,str):
     pairs.append(dict(dataset=dsname,budget_ms=budget,baseline_family=fam,
                       CBI_method=cbi,baseline_method=other,n_paired=0,combined_wins=0,
                       combined_win_fraction=np.nan,remark='N/A in pilot'))
     continue
    a=df[(df.dataset==dsname)&(df.budget_ms==budget)&(df.method==cbi)&(df.ready)]
    b=df[(df.dataset==dsname)&(df.budget_ms==budget)&(df.method==other)&(df.ready)]
    merged=a[['seed','time_ms','train','val','test']].merge(
     b[['seed','time_ms','train','val','test']],on='seed',suffixes=('_cbi','_base'))
    if merged.empty:
     pairs.append(dict(dataset=dsname,budget_ms=budget,baseline_family=fam,
                       CBI_method=cbi,baseline_method=other,n_paired=0,combined_wins=0,
                       combined_win_fraction=np.nan,remark='N/A in confirmation'))
     continue
    dtime=(merged.time_ms_base-merged.time_ms_cbi).to_numpy()
    wins=(merged.time_ms_cbi<=merged.time_ms_base)
    for metric in ('train','val','test'):
     wins &= merged[f'{metric}_cbi']<=merged[f'{metric}_base']
    strict=(dtime>0)
    for metric in ('train','val','test'):
     strict |= merged[f'{metric}_cbi']<merged[f'{metric}_base']
    wins=wins & strict
    pairs.append(dict(dataset=dsname,budget_ms=budget,baseline_family=fam,
      CBI_method=cbi,baseline_method=other,n_paired=len(merged),
      n_seed_target=spec['seeds'],combined_wins=int(wins.sum()),
      combined_win_fraction=float(np.mean(wins)),remark='complete' if len(merged)==spec['seeds'] else 'partial ready'))
    for endpoint in ('time_ms','train','val','test'):
     diff=(merged[f'{endpoint}_base']-merged[f'{endpoint}_cbi']).to_numpy()
     avg,lo,hi=_mean_ci(diff)
     # Correct only for genuine 30-seed complete paired confirmation.
     is_confirm=(stage=='confirm' and spec['seeds']>=30 and len(diff)==spec['seeds'])
     p=_paired_one_sided(diff) if is_confirm else np.nan
     hyp.append(dict(dataset=dsname,budget_ms=budget,baseline_family=fam,
       CBI_method=cbi,baseline_method=other,endpoint=endpoint,n_paired=len(diff),
       mean_improvement=avg,ci95_low=lo,ci95_high=hi,p_one_sided=p,
       significant_holm=False))
 pd.DataFrame(pairs).to_csv(folder/'paired_dominance.csv',index=False)
 tests=pd.DataFrame(hyp)
 if len(tests):
  valid=tests.p_one_sided.notna()
  if valid.any():
   adj=multipletests(tests.loc[valid,'p_one_sided'].to_numpy(),alpha=.05,method='holm')
   tests.loc[valid,'p_holm']=adj[1];tests.loc[valid,'significant_holm']=adj[0]
  tests.to_csv(folder/'paired_holm.csv',index=False)
 # Planned method summary and time–quality Pareto figure for each dataset.
 figures=folder/'figures';figures.mkdir(exist_ok=True)
 compact=[]
 for dsname in spec['datasets']:
  a=df[df.dataset==dsname]
  if a.empty:continue
  fig,ax=plt.subplots(figsize=(9,5.8))
  for family in ('CBI','Lloyd','Emeans'):
   methods=sorted(set(cmp[(cmp.dataset==dsname)&(cmp.target==('OfficialEmeans' if family=='Emeans' else family))].method.dropna()))
   for met in methods:
    ss=a[(a.method==met)&(a.ready)]
    if ss.empty:continue
    mean=ss.groupby('budget_ms').agg(time=('time_ms','mean'),test=('test','mean'),n=('seed','nunique'))
    ssmean=mean[mean.n==spec['seeds']]
    if not len(ssmean):continue
    ssmean=ssmean.sort_values('time')
    ax.plot(ssmean.time,ssmean.test,'o-',label=met,alpha=.85,markersize=4)
    for b,row in ssmean.iterrows():
     compact.append(dict(dataset=dsname,budget_ms=b,method=met,time_ms=row.time,test=row.test,n=int(row.n)))
  ax.set(xlabel='Observed complete fit time including initialization (ms)',
         ylabel='Test MSE (nearest-centroid; lower is better)',
         title=dsname+' — held-out time–quality comparison')
  ax.set_xscale('symlog',linthresh=5)
  ax.grid(True,alpha=.2);ax.legend(loc='best',fontsize='x-small',ncol=2)
  fig.tight_layout();fig.savefig(figures/f'{dsname}_pareto.png',dpi=170);plt.close(fig)
 pd.DataFrame(compact).to_csv(folder/'planned_pareto_summary.csv',index=False)
 # All source results stored; never silently convert N/A to a quality value.
 print('Analysis saved under:',folder)
 return folder
