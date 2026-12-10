"""Fail-closed audit; train-only best measured fit at each deadline."""
import sys,json
from pathlib import Path
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).parent/'engine'))
from gpu_p2_fix4_runtime import committed,atomic_json
out=Path(sys.argv[1]);c=json.loads((out/'resume_contract.json').read_text());frames=[];missing=[];partial='--partial' in sys.argv[2:]
for m,t in c['cpu_jobs']+c['gpu_jobs']:
    job=out/'jobs'/f'{m}_t{t}'
    for d in c['cases']:
        for s in c['seeds']:
            if not committed(job,d,s):
                missing.append(dict(method=m,threads=t,dataset=d,seed=s))
                if partial:continue
                raise AssertionError(f'Uncommitted {m} {t} {d} {s}')
            z=pd.read_csv(job/f'{d}_{s}.csv');assert (z.method==m).all() and (z.threads==t).all() and (z.dataset==d).all() and (z.seed==s).all();frames.append(z)
if partial:atomic_json(out/'missing_jobs.json',missing)
if not frames:raise RuntimeError('No valid committed jobs')
raw=pd.concat(frames,ignore_index=True);keys=['dataset','seed','init'];hs=['init_sha256','train_sha256','val_sha256','test_sha256'];audit=raw.groupby(keys)[hs].nunique(dropna=False);audit.to_csv(out/'hash_audit.csv')
assert (partial or len(audit)==len(c['cases'])*len(c['seeds'])*2) and (audit==1).all().all() and raw[hs].notna().all().all(),'Common input mismatch'
ready=raw[raw.ready];assert (ready.time_ms<=ready.budget_ms+1e-8).all() and np.isfinite(ready[['train','val','test']]).all().all()
ks=keys+['method','threads','budget_ms'];eligible=ready[~ready.stage.str.contains('INIT_ONLY',case=False,na=False)];best=eligible.sort_values(['train','time_ms','iterations']).drop_duplicates(ks)
all_keys=raw[ks].drop_duplicates();avail=all_keys.merge(best[ks].assign(fit_available=True),on=ks,how='left');avail['fit_available']=avail['fit_available'].eq(True)
raw.to_csv(out/'raw_checkpoint_results.csv',index=False);best.to_csv(out/'best_fit_only.csv',index=False);avail.to_csv(out/'fit_only_availability.csv',index=False)
ref=best[(best.method=='RDA-CPU')&(best.threads==1)][keys+['budget_ms','test']].rename(columns={'test':'rda_test'});paired=best.merge(ref,on=keys+['budget_ms']);paired['relative_improvement']=(paired.test-paired.rda_test)/paired.test.replace(0,np.nan);paired.to_csv(out/'paired_fit_only.csv',index=False)
atomic_json(out/('SERIES_A_PARTIAL_AUDIT.json' if partial else 'SERIES_A_AUDIT_PASS.json'),dict(jobs=len(frames),missing_jobs=len(missing),input_groups=len(audit),rows=len(raw),selected=len(best)))
print('SERIES A PARTIAL AUDIT' if partial else 'SERIES A AUDIT PASS',len(frames),len(audit),flush=True)
