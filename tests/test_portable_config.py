"""Policy unit tests without requiring a GPU."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'/'engine'))
from portable_config import select_threads, emeans_policy, emeans_model, run_name

def test_threads():
    for n in (1,2,3,7,23):
        for mode,candidates in [('smoke',[1,2]),('confirm',[1,2,4,8])]:
            assert select_threads({'usable':list(range(n))},mode)==[t for t in candidates if t<=n]

def test_backends():
    for cap in ('7.0','7.5','8.0','8.9','12.0'):
        policy=emeans_policy(cap)
        fake=lambda *a,**kw:kw
        args=emeans_model(policy,fake,fake,64,16,seed=1)
        assert args['assignment_backend']==('native' if float(cap)<8 else 'triton')
        if float(cap)<8:assert 'quantizer' in args and args['quantizer'] is None

def test_contract_name():
    c={'mode':'smoke','gpu':'Tesla T4, 15360 MiB, 580.82.07, 7.5','cores':[0]}
    assert run_name(c)==run_name(dict(reversed(list(c.items()))))
    assert run_name(c)!=run_name(dict(c,cores=[0,1]))
    assert run_name(c)!=run_name(dict(c,gpu=None))
