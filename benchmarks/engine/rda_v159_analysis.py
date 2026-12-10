"""Read v159 thread-count experiments: do not collapse time budgets or init series.
Only fixed iteration counts permit an interpretable speedup number.
"""
from pathlib import Path
import argparse,os
import pandas as pd,numpy as np

def analyze(root,mode='smoke'):
    root=Path(root)
    parts=[]
    for thread_dir in sorted(root.glob('threads_*')):
        try:p=int(thread_dir.name.split('_')[-1])
        except ValueError:continue
        csv=thread_dir/mode/'all_results.csv'
        if csv.exists():
            z=pd.read_csv(csv);z['threads']=p;parts.append(z)
    if not parts:raise FileNotFoundError('No all_results.csv for stage '+mode)
    df=pd.concat(parts,ignore_index=True)
    out=root/'summary'/mode;out.mkdir(parents=True,exist_ok=True)
    keys=['dataset','seed','init','method','iterations','budget_ms','threads']
    if df.duplicated(keys).any():raise AssertionError('duplicate rows')
    if (df.loc[df.ready,'time_ms']>df.loc[df.ready,'budget_ms']+1e-7).any():raise AssertionError('deadline violation')
    df.to_csv(out/'all_threads_long.csv',index=False)
    # Main comparison: each method/budget chosen by TRAIN ONLY, exploratory visual reporting;
    # individual per-seed rows kept, not a substitute for frozen-plan confirm.
    selected=(df[df.ready].sort_values(['train','time_ms','iterations'])
              .drop_duplicates(['dataset','seed','init','threads','budget_ms','method']))
    selected.to_csv(out/'train_selected_by_seed.csv',index=False)
    agg=(selected.groupby(['dataset','init','threads','budget_ms','method'])
         .agg(n_seeds=('seed','nunique'),time_ms=('time_ms','mean'),train=('train','mean'),val=('val','mean'),test=('test','mean'))
         .reset_index())
    agg.to_csv(out/'budget_tradeoff_summary.csv',index=False)
    # Primary confirm reporting: use the SAME v158 Pilot-frozen parameter/iteration
    # choice at all thread counts, without Validation/Test-based selection.
    freeze_file=Path(__file__).with_name('frozen_plan_v158.csv')
    if freeze_file.exists():
        plan=pd.read_csv(freeze_file)
        plan=plan[plan.freeze_status.eq('FROZEN')].copy()
        plan['iterations']=plan['iterations'].astype(int)
        cols=['dataset','init','method','budget_ms','iterations']
        ff=df.merge(plan[cols],how='inner',on=cols,validate='many_to_one')
        ff.to_csv(out/'frozen_v158_by_seed.csv',index=False)
        summ=ff.groupby(['dataset','init','threads','budget_ms','method','iterations']).agg(
            n_seeds=('seed','nunique'),n_ready=('ready','sum'),
            mean_time_ms=('time_ms','mean'),mean_train=('train','mean'),
            mean_val=('val','mean'),mean_test=('test','mean')).reset_index()
        summ.to_csv(out/'frozen_v158_budget_summary.csv',index=False)
    # For fixed baseline iteration counts, compare SAME work, SAME seed, SAME initial centroid.
    maxbudget=df.budget_ms.max()
    fixed=df[(df.ready)&(df.iterations>0)&(df.budget_ms==maxbudget)].copy()
    pivot=fixed.pivot_table(index=['dataset','seed','init','method','iterations'],columns='threads',values='time_ms',aggfunc='first')
    rows=[]
    if 1 in pivot.columns:
        for p in pivot.columns:
            if p==1:continue
            matched=pivot[[1,p]].dropna()
            for ix,row in matched.iterrows():
                t1,tp=float(row[1]),float(row[p])
                if tp>0:
                    rows.append(dict(zip(['dataset','seed','init','method','iterations'],ix),threads=int(p),t1_ms=t1,tp_ms=tp,speedup=t1/tp,parallel_efficiency=t1/tp/p))
    speed=pd.DataFrame(rows)
    speed.to_csv(out/'fixed_iteration_paired_speedup.csv',index=False)
    if len(speed):
        summary=speed.groupby(['dataset','init','method','iterations','threads']).agg(n_seeds=('seed','nunique'),mean_speedup=('speedup','mean'),median_speedup=('speedup','median'),mean_efficiency=('parallel_efficiency','mean')).reset_index()
        summary.to_csv(out/'fixed_iteration_speedup_summary.csv',index=False)
    print('STAGE',mode,'records',len(df),'threads',sorted(df.threads.unique().tolist()),'completed',int(df.ready.sum()),flush=True)
    print('OUTPUT',out,flush=True)
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--mode',default='smoke')
    args=ap.parse_args();analyze(args.root,args.mode)
