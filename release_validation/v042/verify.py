"""Audit machine results. All ratios use timings from one invocation."""
import json, sys, hashlib
from pathlib import Path
import pandas as pd, numpy as np
def verify(out, pilot, base):
    def read(name):return json.loads((out/name).read_text())
    meta=read('contract.json')
    expected=10 if pilot else 150
    assert meta['version']=='0.4.2' and meta['pilot']==pilot and meta['groups']==expected
    assert meta['reps']==4 and meta['reheats']==20 and meta['threads']==1
    assert meta['methods']=={'cpu':None,'rank4096':4096,'rank8192':8192,'rank_auto':'auto'}
    for f in ['auto_blocks.py','dense_benchmark.py','cpu_reference.csv']:
        assert meta['files'][f]==hashlib.sha256((base/f).read_bytes()).hexdigest()
    a=pd.read_csv(out/'timing.csv',float_precision='round_trip')
    ref=pd.read_csv(base/'cpu_reference.csv')
    if pilot:ref=ref.query('d==32 and seed==964001')
    assert len(ref)==expected and len(a)==expected*16 and set(a.job)==set(ref.job)
    assert set(a.method)==set(meta['methods']) and set(a.rep)==set(a.position)=={0,1,2,3}
    for k in [['job','rep','method'],['job','method','position'],['job','rep','position']]:
        assert not a.duplicated(k).any()
    records=[]
    for j in sorted(ref.job):
        rows=read(j+'.json')
        assert len(rows)==16 and all(x['job']==j for x in rows)
        records.extend(rows)
    def sort(x):return x.sort_values(['job','method','rep']).reset_index(drop=True).sort_index(axis=1)
    raw=pd.DataFrame(records)
    # CSV represents both integer caps and "auto" as text.
    for frame in (a,raw):
        frame['requested_block_rows']=frame['requested_block_rows'].astype('string')
    pd.testing.assert_frame_equal(sort(a),sort(raw),check_exact=True,check_dtype=False)
    assert np.isfinite(a[['wall_ms','train','val','test']]).all().all() and (a.wall_ms>0).all()
    g=a.query('method!="cpu"')
    assert g[['candidate_ms','block_rows','estimated_vram_bytes','vram_budget_bytes','calls','gemms','completed_blocks','oom_retries']].notna().all().all()
    assert (g.estimated_vram_bytes<=g.vram_budget_bytes).all() and (g.calls==66).all()
    assert (g.block_rows>0).all() and (g.block_rows<=g.n).all()
    assert (g.gemms>=g.completed_blocks).all()
    clean=g[g.oom_retries==0]
    assert (clean.gemms==66*np.ceil(clean.n/clean.block_rows)).all()
    fields=['train_sha','val_sha','test_sha','init_sha','final_sha','trace_sha']
    assert a[fields].notna().all().all()
    differs=a.groupby('job')[fields+['train','val','test']].nunique().gt(1).any(axis=1)
    cpu=a[a.method=='cpu']
    same=cpu.merge(ref,on=['job','n','d','k','seed','init']+fields,validate='many_to_one')
    summary={'groups':expected,'runs':len(a),'gpu_runs':len(g),
             'mismatch_groups':int(differs.sum()),'reference_mismatches':expected-same.job.nunique(),
             'retry_runs':int((g.oom_retries>0).sum()),
             'auto_multi_block_runs':int(((g.method=='rank_auto')&(g.block_rows<g.n)).sum())}
    k=['n','d','k','seed','init','rep']
    w=a.pivot(index=k,columns='method',values='wall_ms')
    r=w[['cpu','rank4096','rank8192']].div(w.rank_auto,axis=0)
    m=r.groupby(level=k[:-1]).median().groupby(level=k[:3]).median()
    old=pd.read_csv(out/'shapes.csv').set_index(k[:3]).sort_index()
    for col in m:np.testing.assert_allclose(m[col],old[col+'_over_auto'],rtol=1e-12)
    m.columns=[s+'_over_auto' for s in m]
    m['pct_saved_vs_4096']=100*(1-1/m.rank4096_over_auto)
    m['pct_saved_vs_8192']=100*(1-1/m.rank8192_over_auto)
    m.to_csv(out/'speed.csv')
    m.groupby(level='n').median().to_csv(out/'by_size.csv')
    summary['status']='review' if any(summary[s] for s in ('mismatch_groups','reference_mismatches','retry_runs')) else 'verified'
    (out/'verification.json').write_text(json.dumps(summary,indent=2))
    print(summary)
    return summary
if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2]=='pilot',Path(__file__).resolve().parent)
