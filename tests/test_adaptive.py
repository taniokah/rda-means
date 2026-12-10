import sys, json, subprocess
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'/'engine'))
from adaptive_cap_search import adaptive_search
from gpu_p2_cap_search import search_caps
from trial_checkpoint import TrialStore
from trial_supervisor import supervise
B=(5,50,500,1000,2000,10000,60000)

def test_linear_speed_and_budget():
    fn=lambda c:dict(elapsed_ms=8+1.23*c,official_early_stop=False)
    a=adaptive_search(fn,B,True); l=search_caps(fn,B,True)
    assert sum(p['elapsed_ms'] for p in a['probes']) < .5*sum(p['elapsed_ms'] for p in l['probes'])
    assert len(a['probes'])<=4+3*len(B)
    assert all(p['cap']%0.25==0 for p in a['probes'])
    assert all(c['largest_feasible_cap'] is not None for c in a['coverage'][1:])
    assert a['coverage'][-1]['largest_feasible_cap']*1.23+8>=54000

def test_censored_not_measured():
    a=adaptive_search(lambda c:dict(censored=True,elapsed_ms=None) if c>=20 else dict(elapsed_ms=c*5),B,True)
    assert any(p.get('censored') for p in a['probes'])
    assert all(c['largest_feasible_cap'] is None or c['largest_feasible_cap']<20 for c in a['coverage'])
    assert any(c['censored_cap'] for c in a['coverage'])

def test_early_stop_and_minimum():
    a=adaptive_search(lambda c:dict(elapsed_ms=10,official_early_stop=True),B)
    assert len(a['probes'])==1 and a['coverage'][0]['largest_feasible_cap'] is None
    assert a['coverage'][1]['state']=='OFFICIAL_EARLY_STOP_WITHIN_BUDGET'

def test_resume_and_integrity(tmp_path):
    store=TrialStore(tmp_path,dict(method='m',dataset='d',seed=1,init='random'))
    store.save(1,dict(elapsed_ms=5.),[dict(ready=np.bool_(True),n=np.int64(3),train=np.nan)])
    assert store.load(1)['rows'][0]['ready'] is True
    assert store.load(1)['rows'][0]['n']==3
    p=store.path(1);z=json.loads(p.read_text());z['payload']['timing']['elapsed_ms']=1;p.write_text(json.dumps(z))
    with pytest.raises(RuntimeError):store.load(1)

def test_supervisor_timeout_and_resume(tmp_path):
    # Child hangs in first trial, supervisor kills process and records censoring.
    script=tmp_path/'child.py';engine=Path(__file__).resolve().parents[1]/'benchmarks'/'engine'
    script.write_text(f'''import sys,time\nfrom pathlib import Path\nsys.path.insert(0,{str(engine)!r})\nfrom trial_checkpoint import TrialStore\njob=Path(sys.argv[1]);s=TrialStore(job/'trials',dict(method='m',dataset='d',seed=1,init='random'))\nif s.load(1) is None:\n s.start(job/'active_trial.json',1);time.sleep(60)\nelse:\n assert s.load(1)['timing']['censored'];print('RESUME SKIP',flush=True)\n''')
    import os
    assert supervise([sys.executable,str(script),str(tmp_path)],os.environ.copy(),tmp_path,adaptive=True,wall_limit=.2,max_restarts=2)==0
    s=TrialStore(tmp_path/'trials',dict(method='m',dataset='d',seed=1,init='random'))
    assert s.load(1)['timing']['elapsed_ms'] is None
