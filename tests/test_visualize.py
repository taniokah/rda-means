import json,sys
from pathlib import Path
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
from visualize import load_audited

def fixture(p,partial=False):
    c=dict(mode='smoke',cases=['sample'],seeds=[961501],cpu_jobs=[['RDA-CPU',1],['Lloyd',1]],gpu_jobs=[])
    (p/'resume_contract.json').write_text(json.dumps(c))
    rows=[]
    for m,t in c['cpu_jobs']:
        if partial and m=='Lloyd':continue
        for i in ('random','kmeans++'):
            for b in (5,50,500):
                # Two candidates: lowest train has worse test; never select by test.
                for tr,te in [(1,3),(2,1)]:
                    rows.append(dict(dataset='sample',seed=961501,init=i,method=m,threads=t,budget_ms=b,format='native_dense',ready=True,time_ms=1,stage='FIT',iterations=1,train=tr,val=tr,test=te,init_sha256='i',train_sha256='x',val_sha256='v',test_sha256='t'))
    raw=pd.DataFrame(rows);best=raw[raw.train==1];raw.to_csv(p/'raw_checkpoint_results.csv',index=False);best.to_csv(p/'best_fit_only.csv',index=False)
    (p/('SERIES_A_PARTIAL_AUDIT.json' if partial else 'SERIES_A_AUDIT_PASS.json')).write_text(json.dumps(dict(rows=len(raw),selected=len(best))))

def test_complete(tmp_path):
    fixture(tmp_path);_,best,grid,full=load_audited(tmp_path)
    assert full and len(grid)==12 and (grid.outcome=='fit').all() and (best.test==3).all()

def test_partial(tmp_path):
    fixture(tmp_path,True);_,_,grid,full=load_audited(tmp_path)
    assert not full and grid.outcome.value_counts().to_dict()=={'fit':6,'missing':6}

def test_train_only(tmp_path):
    fixture(tmp_path);p=tmp_path/'best_fit_only.csv';best=pd.read_csv(p);best['test']=0;best.to_csv(p,index=False)
    with pytest.raises(ValueError,match='train-only'):load_audited(tmp_path)

def test_demo_budget_grid(tmp_path):
    fixture(tmp_path)
    p=tmp_path/'resume_contract.json';c=json.loads(p.read_text());c['mode']='demo';p.write_text(json.dumps(c))
    for name in ('raw_checkpoint_results.csv','best_fit_only.csv'):
        p=tmp_path/name;z=pd.read_csv(p);extra=z[z.budget_ms==500];z=pd.concat([z,extra.assign(budget_ms=1000),extra.assign(budget_ms=2000)],ignore_index=True);z.to_csv(p,index=False)
    p=tmp_path/'SERIES_A_AUDIT_PASS.json';p.write_text(json.dumps(dict(rows=40,selected=20)))
    _,best,grid,full=load_audited(tmp_path)
    assert full and len(grid)==20 and set(grid.budget_ms)=={5,50,500,1000,2000}
