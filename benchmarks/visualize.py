"""Visualize audited benchmark outputs, never choose a model by test MSE.
Series A and B are separate. Missing/unsupported/not-ready remain distinct.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from engine.demo_profile import DEMO_BUDGETS

KEY = ['dataset', 'seed', 'init', 'method', 'threads', 'budget_ms']
HASH = ['init_sha256', 'train_sha256', 'val_sha256', 'test_sha256']
BUDGETS = [5, 50, 500, 1000, 2000, 10000, 60000]


def load_audited(run):
    run = Path(run)
    contract = json.loads((run/'resume_contract.json').read_text())
    full = (run/'SERIES_A_AUDIT_PASS.json').exists()
    partial = (run/'SERIES_A_PARTIAL_AUDIT.json').exists()
    if full == partial:
        raise ValueError('Require exactly one Series A audit marker (full or partial)')
    marker = json.loads((run/('SERIES_A_AUDIT_PASS.json' if full else 'SERIES_A_PARTIAL_AUDIT.json')).read_text())
    raw = pd.read_csv(run/'raw_checkpoint_results.csv')
    best = pd.read_csv(run/'best_fit_only.csv')
    if len(raw) != marker['rows'] or len(best) != marker['selected']:
        raise ValueError('Audit row count mismatch')
    if raw[HASH].isna().any().any() or not raw.groupby(KEY[:3])[HASH].nunique(dropna=False).eq(1).all().all():
        raise ValueError('Common input mismatch')
    if best.duplicated(KEY).any() or not best.ready.eq(True).all() or (best.time_ms>best.budget_ms+1e-8).any() or best.stage.str.contains('INIT_ONLY',case=False,na=False).any():
        raise ValueError('Invalid selected fits')
    if not np.isfinite(best[['train','val','test']].to_numpy()).all():
        raise ValueError('Nonfinite selected metrics')
    # Validate selection by recomputing the same train-only rule.
    expected = (raw[raw.ready.eq(True) & ~raw.stage.str.contains('INIT_ONLY',case=False,na=False)]
                .sort_values(['train','time_ms','iterations']).drop_duplicates(KEY))
    a=expected.sort_values(KEY).reset_index(drop=True); b=best.sort_values(KEY).reset_index(drop=True)
    if not a[KEY].equals(b[KEY]) or not np.allclose(a[['train','val','test','time_ms']],b[['train','val','test','time_ms']],rtol=1e-12,atol=1e-12):
        raise ValueError('Selected fits do not match train-only rule')
    budgets=BUDGETS[:3] if contract['mode']=='smoke' else list(DEMO_BUDGETS) if contract['mode']=='demo' else BUDGETS
    rows=[(d,s,i,m,t,b) for d in contract['cases'] for s in contract['seeds']
          for i in ('random','kmeans++') for m,t in contract['cpu_jobs']+contract['gpu_jobs'] for b in budgets]
    grid=pd.DataFrame(rows,columns=KEY)
    formats=raw[KEY+['format']].drop_duplicates()
    if formats.duplicated(KEY).any():raise ValueError('Inconsistent format for a condition')
    if len(formats.merge(grid,on=KEY))!=len(formats):raise ValueError('Unexpected result keys')
    grid=grid.merge(formats,on=KEY,how='left',validate='one_to_one')
    if full and grid['format'].isna().any():raise ValueError('Missing rows in full audit')
    grid=grid.merge(best[KEY].assign(fit=True),on=KEY,how='left',validate='one_to_one')
    grid['outcome']=np.select([grid['format'].isna(),grid['format'].eq('unsupported'),grid.fit.eq(True)],['missing','unsupported','fit'],default='no_fit')
    return contract, best, grid, full


def label_rows(df):
    return df.assign(config=df.method+' / '+df.threads.astype(str)+'t')


def draw(run, output, datasets=None, methods=None, threads=None, init='kmeans++', metric='test', budget=None, max_datasets=0):
    run=Path(run);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if max_datasets<0:raise ValueError('max_datasets must be >= 0 (0 = all)')
    c,best,grid,full=load_audited(run)
    budget=max(grid.budget_ms) if budget is None else budget
    if budget not in grid.budget_ms.unique():raise ValueError('Budget not in run')
    if init not in ('random','kmeans++'):raise ValueError('Choose one initialization for plots')
    if metric not in ('train','val','test'):raise ValueError(metric)
    if datasets and not set(datasets)<=set(c['cases']):raise ValueError('Unknown plot dataset')
    if methods and not set(methods)<=set(grid.method):raise ValueError('Unknown plot method')
    if threads and not set(threads)<=set(grid.threads):raise ValueError('Unknown plot threads')
    # Overall status: all planned configurations, all initializations, not a filtered plot.
    coverage=(label_rows(grid).groupby(['config','budget_ms','outcome']).size().unstack(fill_value=0)
              .reindex(columns=['fit','no_fit','unsupported','missing'],fill_value=0).reset_index())
    coverage['supported_observed']=coverage['fit']+coverage.no_fit
    coverage['fit_rate_observed']=coverage['fit']/coverage.supported_observed.replace(0,np.nan)
    coverage.to_csv(output/'availability_by_config.csv',index=False)
    grid.to_csv(output/'condition_status.csv',index=False)
    state=c['mode'].upper()+(' (limited cap grid; illustrative)' if c['mode']=='demo' else '')+(' PILOT SUBSET' if c.get('pilot_subset') else '')+(' | adaptive caps' if c.get('cap_search',{}).get('active') else '')+' | '+('FULL AUDIT' if full else 'PARTIAL AUDIT — incomplete')
    at=coverage[coverage.budget_ms==budget].set_index('config')
    fig,ax=plt.subplots(figsize=(11,max(4,.30*len(at)+1.5)))
    at[['fit','no_fit','unsupported','missing']].plot.barh(stacked=True,ax=ax,color=['#16816d','#e6a23c','#a5a5a5','#b74747'])
    ax.set_xlabel('Planned dataset × seed × initialization conditions');ax.set_ylabel('');ax.set_title(f'Series A | {state} | {budget:g} ms: availability');ax.legend(loc='lower right');fig.tight_layout();fig.savefig(output/'01_availability.png',dpi=150);plt.close(fig)
    # Reference kept even when hidden from the plot. Pair by dataset, seed, init, deadline.
    ref=best[(best.method=='RDA-CPU')&(best.threads==1)][KEY[:3]+['budget_ms',metric]].rename(columns={metric:'reference'})
    pair=best.merge(ref,on=KEY[:3]+['budget_ms'],validate='many_to_one')
    pair=pair[(pair[metric]>0)&(pair.reference>0)].copy()
    pair['ratio_to_rda']=pair[metric]/pair.reference
    pair['rda_improvement_percent']=100*(pair[metric]-pair.reference)/pair[metric]
    pair.to_csv(output/'paired_to_rda_cpu1.csv',index=False)
    ps=(label_rows(pair).groupby(['dataset','init','config','budget_ms']).agg(n=('ratio_to_rda','size'),mean_ratio=('ratio_to_rda','mean'),mean_rda_improvement_pct=('rda_improvement_percent','mean')).reset_index())
    ps.to_csv(output/'paired_summary.csv',index=False)
    # Keep each dataset and initialization separate; report number of observed seeds.
    b=label_rows(best); stats=b.groupby(['dataset','init','config','method','threads','budget_ms']).agg(n=(metric,'size'),mean=(metric,'mean'),sd=(metric,'std'),median_time_ms=('time_ms','median')).reset_index()
    stats['planned_seeds']=len(c['seeds']);stats.to_csv(output/'mse_by_dataset.csv',index=False)
    chosen=list(datasets or c['cases']);chosen=chosen[:max_datasets] if max_datasets else chosen
    b=stats[(stats.init==init)&stats.dataset.isin(chosen)]
    p=label_rows(pair);p=p[(p.init==init)&p.dataset.isin(chosen)&(p.budget_ms==budget)]
    if methods:b=b[b.method.isin(methods)];p=p[p.method.isin(methods)]
    if threads:b=b[b.threads.isin(threads)];p=p[p.threads.isin(threads)]
    if b.empty:print('No trained fits for plot selection; availability still exported.')
    for ix,d in enumerate(chosen,2):
        q=b[b.dataset==d]; pp=p[p.dataset==d]
        if q.empty:continue
        fig,ax=plt.subplots(figsize=(11,6));
        for j,(cfg,g) in enumerate(q.groupby('config')):
            g=g.sort_values('budget_ms').set_index('budget_ms').reindex(sorted(grid.budget_ms.unique()))
            ax.plot(g.index,g['mean'],marker=['o','s','^','D','v','P','X'][j%7],linestyle=['-','--',':','-.'][(j//7)%4],label=cfg,markersize=4)
            if g.sd.notna().any():ax.fill_between(g.index,(g['mean']-g.sd).to_numpy(dtype=float),(g['mean']+g.sd).to_numpy(dtype=float),alpha=.08)
        ax.set_xscale('log');ax.set_xticks(sorted(grid.budget_ms.unique()),[f'{x:g}' for x in sorted(grid.budget_ms.unique())]);ax.set_xlabel('Time budget (ms)');ax.set_ylabel(f'{metric.upper()} MSE');ax.set_title(f'{state} | {d} | {init}\nMean ± SD over available seeds; see n in CSV');ax.grid(alpha=.25);ax.legend(fontsize=8,loc='upper left',bbox_to_anchor=(1,1));fig.tight_layout();fig.savefig(output/f'{ix:02d}_{d}_mse.png',dpi=150,bbox_inches='tight');plt.close(fig)
        if not pp.empty:
            g=pp.groupby('config').ratio_to_rda.agg(['mean','size']).sort_values('mean')
            fig,ax=plt.subplots(figsize=(10,max(3.5,.33*len(g)+1.4)));ax.barh(g.index,g['mean']);ax.axvline(1,color='black',ls='--',lw=1);ax.set_yticks(range(len(g)),[f'{name} (n={int(n)})' for name,n in zip(g.index,g['size'])]);ax.set_xlabel(f'{metric.upper()} MSE / RDA CPU 1t (matched-seed mean)');ax.set_title(f'{state} | {d} | {init} | {budget:g} ms');fig.tight_layout();fig.savefig(output/f'{ix:02d}_{d}_paired.png',dpi=150);plt.close(fig)
    # Separate external Hartigan series; never join to Series A.
    bs=run/'series_b'/('smoke' if c['mode']=='demo' else c['mode'])/'train_only_best.csv'
    if bs.exists() and (run/'BENCHMARK_COMPLETE.json').exists():
        z=pd.read_csv(bs);z=z[z.ready.eq(True)&z.verified.eq(True)&~z.stage.str.contains('INIT_ONLY',case=False,na=False)&(z.time_ms<=z.budget_ms+1e-8)]
        zz=z.groupby(['dataset','init','method','budget_ms'])[metric].agg(['mean','std','count']).reset_index();zz.to_csv(output/'series_b_mse.csv',index=False)
        for d in chosen:
            q=zz[(zz.dataset==d)&(zz.init==init)]
            if q.empty:continue
            fig,ax=plt.subplots(figsize=(8,4));
            for m,g in q.groupby('method'):
                g=g.sort_values('budget_ms');ax.plot(g.budget_ms,g['mean'],marker='o',label=m)
            ax.set_xscale('log');ax.set_xlabel('Series B budget (ms)');ax.set_ylabel(f'{metric.upper()} MSE');ax.set_title(f'Series B (separate protocol) | {c["mode"].upper()} | {d} | {init}');ax.legend();fig.tight_layout();fig.savefig(output/f'B_{d}_mse.png',dpi=150);plt.close(fig)
    info={'mode':c['mode'],'pilot_subset':c.get('pilot_subset',False),'cap_search':c.get('cap_search'),'demo_limited_grid':c['mode']=='demo','source_run':str(run),'audit':'full' if full else 'partial','metric':metric,'init':init,'budget_ms':budget,'plot_datasets':chosen,'plot_methods':methods,'plot_threads':threads,'seeds':c['seeds'],'note':'Descriptive benchmark; missing results excluded from means, paired n reported; Series B separate.'}
    (output/'visualization_manifest.json').write_text(json.dumps(info,indent=2))
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run');p.add_argument('--output',required=True);p.add_argument('--datasets',nargs='+');p.add_argument('--methods',nargs='+');p.add_argument('--threads',nargs='+',type=int);p.add_argument('--init',choices=['random','kmeans++'],default='kmeans++');p.add_argument('--metric',choices=['train','val','test'],default='test');p.add_argument('--budget',type=float);p.add_argument('--max-datasets',type=int,default=0);a=p.parse_args();print(draw(a.run,a.output,a.datasets,a.methods,a.threads,a.init,a.metric,a.budget,a.max_datasets))
