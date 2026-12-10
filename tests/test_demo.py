import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'/'engine'))
from demo_profile import DEMO_BUDGETS, DEMO_CAPS, DEMO_SEED, demo_search
from gpu_p2_cap_search import search_caps
from portable_config import select_threads, run_name

def test_demo_bounded():
    calls=[]
    def probe(cap):
        calls.append(cap)
        return {'elapsed_ms':cap, 'official_early_stop':False}
    r=demo_search(probe,search_caps,True)
    assert calls==[.25,.5,*DEMO_CAPS]
    assert not r['search_complete'] and r['termination']=='DEMO_GRID_EXHAUSTED'
    assert not r['research_envelope'] and len(r['coverage'])==len(DEMO_BUDGETS)
    assert DEMO_SEED==961501

def test_demo_early_stop_and_names():
    r=demo_search(lambda c: {'elapsed_ms':float(c), 'official_early_stop':True},search_caps)
    assert r['termination']=='OFFICIAL_EARLY_STOP' and len(r['probes'])==1
    for n in [1,2,4,16]:
        assert select_threads({'usable':list(range(n))},'demo')==[x for x in [1,2] if x<=n]
    assert run_name({'mode':'demo','gpu':None})!=run_name({'mode':'confirm','gpu':None})
