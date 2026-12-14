import json
import pickle
import numpy as np
import pytest
from scipy import sparse
from rda_means import RDAMeans, BudgetExceededError, ResourceLimitError
from rda_means import _auto

@pytest.fixture
def X():
    rng=np.random.default_rng(978501)
    a=rng.normal(size=(160,16));a[abs(a)<.5]=0
    return a

@pytest.fixture(autouse=True)
def available(monkeypatch):
    # Deterministic resource discovery for selection; one or two real threads.
    import numba
    monkeypatch.setattr(_auto,'cpu_available',lambda:min(2,numba.config.NUMBA_NUM_THREADS))
    monkeypatch.setattr(_auto,'memory_available',lambda:8*1024**3)

@pytest.mark.parametrize('input_format',['dense','csr'])
def test_auto_fit_reports(X,input_format):
    a=sparse.csr_matrix(X) if input_format=='csr' else X
    m=RDAMeans(6,backend='auto',device='auto',max_threads=2,max_memory_mb=256,time_budget_ms=500,warmup=True).fit(a,checkpoints=(50,500))
    r=m.get_execution_report()
    assert m.selected_backend_=='dense' and m.selected_device_=='cpu'
    assert 1<=m.selected_threads_<=2 and m.selected_time_budget_ms_==500
    assert r['estimated_ram_bytes']<=256*2**20
    assert r['arrival_within_budget'] and r['snapshot_arrival_ms']<=500+1e-7
    assert r['converged'] is None and m.selection_reason_
    assert m.best_objective_<=m.inertia_
    assert m.optimization_time_ms_>0 and r['engine_deadline_ms']>0
    assert m.objective_history_[-1]['objective']==m.inertia_
    assert np.array_equal(m.labels_,m.predict(a))
    assert np.array_equal(m.predict(a),pickle.loads(pickle.dumps(m)).predict(a))
    assert m.backend=='auto' and m.device=='auto' and m.time_budget_ms==500
    json.dumps(r,allow_nan=False);r['selection_reasons'].clear();assert m.selection_reason_
    if input_format=='csr':assert (a!=sparse.csr_matrix(X)).nnz==0
    else: assert np.array_equal(a,X)

@pytest.mark.parametrize('policy',['fast','balanced','quality'])
def test_auto_time_policy(X,policy):
    m=RDAMeans(6,backend='auto',policy=policy,time_budget_ms='auto',max_time_budget_ms=1000,max_threads=1,warmup=True).fit(X)
    r=m.get_execution_report()
    assert 0<m.selected_time_budget_ms_<=1000
    assert r['time_safety_factor']==_auto.POLICIES[policy][0]
    assert r['uncapped_time_budget_ms']>=m.selected_time_budget_ms_
    assert r['warnings'] and len(m.objective_history_)>=1
    assert m.time_budget_ms=='auto'

@pytest.mark.parametrize('mode',['csr_cpu','dense_cpu'])
def test_calibration_values(mode):
    b=[_auto.auto_budget(5000,512,64,.1,'random',mode,p,60000)[0] for p in _auto.POLICIES]
    assert b[0]<=b[1]<=b[2]


def test_guard_no_density_scan(X,monkeypatch):
    def unexpected(*args,**kwargs):raise AssertionError('Dense scan must be skipped')
    monkeypatch.setattr(np,'count_nonzero',unexpected)
    m=RDAMeans(6,backend='auto',time_budget_ms=.00001,warmup=False,max_threads=1)
    with pytest.raises(BudgetExceededError):m.fit(X)
    r=m.get_execution_report();assert r['density_scan_skipped'] and r['short_time_guard']
    assert r['selected_backend']=='dense' and r['selected_threads']==1
    assert m.termination_reason_=='no_snapshot_within_budget'
    assert not hasattr(m,'cluster_centers_')


def test_limits_fail_before_conversion(X):
    m=RDAMeans(6,backend='auto',time_budget_ms=500,max_memory_mb=.001,warmup=False)
    with pytest.raises(ResourceLimitError):m.fit(X)
    assert m.termination_reason_=='no_feasible_configuration'
    assert not hasattr(m,'cluster_centers_')


def test_explicit_csr_sparse_selection(X):
    a=X.copy();a[:,1:]=0
    m=RDAMeans(3,backend='auto',time_budget_ms=500,max_threads=1,warmup=True).fit(a)
    assert m.selected_backend_=='csr' and m.selected_threads_==1
    assert np.isfinite(m.inertia_)


def test_manual_mode_and_failed_refit(X):
    m=RDAMeans(4,time_budget_ms=500,warmup=True).fit(X)
    assert m.get_execution_report()['selection_model']=='native' and m.selected_threads_==1
    with pytest.raises(ValueError):m.fit([[float('nan'),1],[2,3]])
    with pytest.raises(RuntimeError):m.predict(X)
    assert m.termination_reason_=='fit_error'


def test_cuda_unavailable(X,monkeypatch):
    monkeypatch.setattr(_auto,'gpu_available',lambda:(None,None))
    m=RDAMeans(4,backend='auto',device='cuda',time_budget_ms=500,warmup=False)
    with pytest.raises(ResourceLimitError):m.fit(X)
    assert m.termination_reason_=='no_feasible_configuration'


def test_selector_constraints():
    n,d,k=5000,512,64;rho=.03;csr_bytes=16*int(n*d*rho)+8*(n+1)
    c,ok,bad,_=_auto.choose(n=n,d=d,k=k,rho=rho,csr_bytes=csr_bytes,source_bytes=8*n*d,origin='dense',budget=500,max_threads=8,ram=4*1024**3,vram=0,backend='auto',device='auto',parallel_mode='native',gpu_mode='both',n_threads=1)
    assert c['mode']=='csr_cpu' and c['threads']==1
    assert all(r['estimated_vram_bytes']==0 for r in ok)
    assert any(r['mode']=='gpu_both' for r in bad)
