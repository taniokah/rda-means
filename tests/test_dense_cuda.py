"""Array-protocol tests are CPU-only. A separate live CUDA test skips without a GPU."""
import json,sys,types
import numpy as np
import pytest
from scipy import sparse
from rda_means import RDAMeans,ResourceLimitError,_auto
from rda_means._engine import dense_cuda as dc, v148_full64 as core, cbi_random_init_v150 as adapter
from rda_means._engine.rda_matched_init_v157 import shared_centers

class FakePool:
    limit=0
    def get_limit(self):return self.limit
    def set_limit(self,size):self.limit=size
class ArrayCPU:
    # Test protocol only. Never used by the installed package.
    asarray=staticmethod(np.asarray)
    asnumpy=staticmethod(np.array)
    ascontiguousarray=staticmethod(np.ascontiguousarray)
    argsort=staticmethod(np.argsort)
    argmin=staticmethod(np.argmin)
    any=staticmethod(np.any)
    take_along_axis=staticmethod(np.take_along_axis)
    int32=np.int32
    def __init__(self):
        self.pool=FakePool()
        self.cuda=types.SimpleNamespace(runtime=types.SimpleNamespace(
            getDeviceCount=lambda:1,memGetInfo=lambda:(2**31,2**31)),
            get_current_stream=lambda:types.SimpleNamespace(synchronize=lambda:None))
    def get_default_memory_pool(self):return self.pool

@pytest.fixture
def shim(monkeypatch):
    obj=ArrayCPU()
    monkeypatch.setitem(sys.modules,'cupy',obj)
    return obj

def fixed(X,k,kind,ranker):
    C=shared_centers(X,k,33,kind).astype(np.float32)
    with adapter.patch_one():
        return core.fit_path(X,[C,C],[33*193]*2,budgets=(1e8,),init_mode='random_single',ranker=ranker,
            chunk=256,greedy_sweeps=4,q_greedy=4,qmeta=24,qrepair=16,qrepair_first=8 if k>=64 else 16,
            qrepair_second=16,proposal_fraction=.55,long_schedule='high',ranking_policy='f64',
            max_reheats=4,patience=10000,initial_precision='f32',greedy_precision='f32')

@pytest.mark.parametrize('k',[2,16,32,64])
@pytest.mark.parametrize('kind',['random','kmeans++'])
@pytest.mark.parametrize('mode',dc.MODES)
def test_trace(shim,k,kind,mode):
    X=np.random.default_rng(8).normal(size=(240,19))
    rank=dc.DenseCandidates(mode)
    a=fixed(X,k,kind,None);b=fixed(X,k,kind,rank)
    assert len(a[0])==len(b[0]) and b[2]['reheats']==4
    for x,y in zip(a[0],b[0]):
        assert (x['stage'],x['heat'],x['moved'])==(y['stage'],y['heat'],y['moved'])
        np.testing.assert_array_equal(x['centers'],y['centers'])
    assert rank.stats['input_uploads']==2
    assert rank.stats['stages']['proposal']==4 and rank.stats['stages']['repair']==8
    assert bool(rank.stats['ranked_rows'])==(mode=='dense_rank')

@pytest.mark.parametrize('mode',dc.MODES)
def test_tiles_ties(shim,mode):
    X=np.ones((4101,5));S=np.ones((32,5));N=np.ones(32)
    rank=dc.DenseCandidates(mode,block_rows=4096)
    for q in (2,24,32):
        a=rank.find(X,S,N,q,'repair')
        np.testing.assert_array_equal(a,dc.host_top(np.zeros((4101,32)),q))
    assert rank.stats['gemms']==6 and rank.stats['input_uploads']==1
    assert rank.stats['cpu_tie_rows']==(3*len(X) if mode=='dense_rank' else 0)
    rank.reset()
    assert not rank.cache and rank.stats['calls']==0

@pytest.mark.parametrize('device,backend,mode', [('cuda','native','index'),('gpu','dense','dense_rank'),('cuda','auto','dense')])
def test_facade(shim,device,backend,mode):
    x=np.random.default_rng(12).normal(size=(100,10))
    m=RDAMeans(8,device=device,backend=backend,gpu_mode=mode,warmup=False,max_threads=1)
    m.fit(x,checkpoints=(1.,1000.))
    assert m.selected_device_=='cuda' and m.selected_backend_=='dense'
    assert m.gpu_profile_['gemms']>0 and shim.pool.limit==0
    assert m.get_execution_report()['gpu_profile']==m.gpu_profile_
    np.testing.assert_array_equal(m.labels_,m.predict(x))
    json.dumps(m.get_execution_report())
    assert set(m.checkpoints_)=={1.,1000.}
    assert m.selected_mode_==('gpu_dense_rank' if mode=='dense_rank' else 'gpu_dense')

def test_limits_and_rejection(shim,monkeypatch):
    x=np.eye(16)
    with pytest.raises(ResourceLimitError):
        RDAMeans(4,device='cuda',gpu_mode='dense',max_gpu_memory_mb=1).fit(x)
    with pytest.raises(ResourceLimitError):
        RDAMeans(4,device='cuda',gpu_mode='dense').fit(sparse.csr_matrix(x))
    with pytest.raises(ValueError):
        RDAMeans(4,device='cpu',gpu_mode='dense_rank').fit(x)
    monkeypatch.setattr(_auto,'gpu_available',lambda:(None,None))
    with pytest.raises(ResourceLimitError):
        RDAMeans(4,backend='dense',device='cuda').fit(x)

def test_cpu_default(shim):
    x=np.random.default_rng(90).normal(size=(170,4))
    m=RDAMeans(8,backend='auto',device='auto',warmup=False,max_threads=1).fit(x)
    assert m.selected_device_=='cpu' and m.gpu_profile_ is None

@pytest.mark.parametrize('mode',dc.MODES)
def test_live_cuda(mode):
    cp,_=_auto.gpu_available()
    if cp is None:pytest.skip('Requires working CUDA and CuPy')
    X=np.random.default_rng(9).normal(size=(401,13))
    r=dc.DenseCandidates(mode)
    v=fixed(X,32,'random',r)
    assert np.isfinite(v[1][-1]['centers']).all() and r.stats['gemms']>0
    S=X[:32].copy();N=np.ones(32)
    cs,g=r.find(X,S,N,24,'proposal')
    z=np.sum(S*S,axis=1)[None,:]-2*(X@S.T)
    np.testing.assert_allclose(g,np.diff(np.sort(z)[:,:2],axis=1).ravel(),atol=1e-10)
    np.testing.assert_array_equal(np.sort(cs),np.sort(np.argsort(z)[:,:24]))

@pytest.mark.parametrize('rows', [0, -1, 1.5, None, '4096', True, np.bool_(False)])
def test_block_rows_validation(rows):
    with pytest.raises(ValueError, match='gpu_block_rows'):
        RDAMeans(2,gpu_block_rows=rows).fit(np.eye(5))


@pytest.mark.parametrize('mode',dc.MODES)
@pytest.mark.parametrize('n',[4096,4097,8192,8193,16385])
def test_auto_block_boundaries(shim,n,mode):
    X=np.random.default_rng(n).normal(size=(n,8))
    S=X[:16].copy()
    auto=dc.DenseCandidates(mode)
    ref=dc.DenseCandidates(mode,block_rows=4096)
    expected=ref.find(X,S,np.ones(16),4,'repair')
    actual=auto.find(X,S,np.ones(16),4,'repair')
    np.testing.assert_array_equal(expected,actual)
    assert auto.stats['gemms']==1 and auto.stats['block_rows']==n
    assert ref.stats['gemms']==(n+4095)//4096
    assert auto.stats['input_strategy']=='resident'
    assert ref.stats['requested_block_rows']==4096


@pytest.mark.parametrize('mode',dc.MODES)
def test_stream_all_stages(shim,mode):
    X=np.random.default_rng(77).normal(size=(255,19))
    k=32
    base=(16<<20)+24*k*19+32*k
    row=8*19+(64*k+32 if mode=='dense_rank' else 8*k)
    r=dc.DenseCandidates(mode,budget_bytes=base+row*17)
    cpu=fixed(X,k,'random',None)
    gpu=fixed(X,k,'random',r)
    assert r.stats['input_strategy']=='stream' and not r.cache
    assert r.stats['block_rows']==17 and r.stats['gemms']==15*r.stats['calls']
    assert r.stats['estimated_vram_bytes']==r.stats['vram_budget_bytes']
    assert r.stats['input_uploads']==r.stats['gemms']
    assert len(cpu[0])==len(gpu[0])
    for a,b in zip(cpu[0],gpu[0]):
        np.testing.assert_array_equal(a['centers'],b['centers'])
        assert a['moved']==b['moved']


def test_pool_and_model_limit(shim):
    X=np.random.default_rng(82).normal(size=(210,16))
    shim.pool.used_bytes=lambda: 2<<20
    shim.pool.limit=(18<<20)+60000
    original=shim.pool.limit
    model=RDAMeans(16,device='cuda',gpu_mode='dense_rank',gpu_block_rows=101,
                   warmup=False,time_budget_ms=2000,max_gpu_memory_mb=64,n_threads=1)
    model.fit(X)
    assert shim.pool.limit==original
    profile=model.gpu_profile_
    assert profile['vram_budget_bytes']==original-(2<<20)
    assert profile['input_strategy']=='stream' and profile['block_rows']<101
    assert profile['estimated_vram_bytes']<=profile['vram_budget_bytes']
    assert profile['completed_blocks']==profile['blocks_per_call']*profile['calls']
    model.max_gpu_memory_mb=1
    with pytest.raises(ResourceLimitError):model.fit(X)
    assert shim.pool.limit==original and not hasattr(model,'cluster_centers_')


def test_manual_oversized_cap_and_automatic_memory(shim):
    shim.cuda.runtime.memGetInfo=lambda:(100<<20,200<<20)
    r=dc.DenseCandidates('dense',block_rows=np.int32(300))
    r.initial(np.eye(5),np.eye(5))
    assert r.stats['block_rows']==5 and r.stats['vram_budget_bytes']==70<<20
    json.dumps(r.report())


def test_retry_same_offset(shim,monkeypatch):
    class DeviceOOM(MemoryError):pass
    shim.cuda.memory=types.SimpleNamespace(OutOfMemoryError=DeviceOOM)
    X=np.random.default_rng(91).normal(size=(43,9))
    S=X[:8].copy()
    expected=dc.DenseCandidates('dense_rank').find(X,S,np.ones(8),4,'repair')
    r=dc.DenseCandidates('dense_rank',block_rows=16)
    old=r._tile
    offsets=[]
    def limited(x,cd,nd,lo,hi,*rest):
        offsets.append(lo)
        if lo>=16 and hi-lo>8:raise DeviceOOM()
        return old(x,cd,nd,lo,hi,*rest)
    monkeypatch.setattr(r,'_tile',limited)
    np.testing.assert_array_equal(r.find(X,S,np.ones(8),4,'repair'),expected)
    assert offsets==[0,16,16,16,24,32,40]
    assert r.stats['oom_retries']==2 and r.stats['block_rows']==8
    assert r.stats['completed_blocks']==5 and r.stats['calls']==1
    assert not r.cache
    r.reset()
    assert r.stats['oom_retries']==0 and r.stats['block_rows'] is None


def test_allocation_failures(shim,monkeypatch):
    class DeviceOOM(MemoryError):pass
    shim.cuda.memory=types.SimpleNamespace(OutOfMemoryError=DeviceOOM)
    r=dc.DenseCandidates('dense_rank',block_rows=2)
    def fail(*a):raise DeviceOOM()
    monkeypatch.setattr(r,'_tile',fail)
    with pytest.raises(ResourceLimitError,match='one row'):r.initial(np.eye(8),np.eye(8))
    def bug(*a):raise RuntimeError('not an allocation failure')
    monkeypatch.setattr(r,'_tile',bug)
    with pytest.raises(RuntimeError,match='not an allocation'):r.initial(np.eye(8),np.eye(8))


def test_budget_limit_restored_on_error(shim,monkeypatch):
    shim.pool.limit=500<<20
    def bad(*a):raise RuntimeError('simulated unrelated GPU failure')
    monkeypatch.setattr(dc.DenseCandidates,'_tile',bad)
    m=RDAMeans(4,device='cuda',gpu_mode='dense_rank',max_gpu_memory_mb=100,warmup=False)
    with pytest.raises(RuntimeError,match='simulated'):m.fit(np.eye(20))
    assert shim.pool.limit==500<<20


@pytest.mark.parametrize('mode',dc.MODES)
def test_live_cuda_auto_and_stream(mode):
    cp,_=_auto.gpu_available()
    if cp is None:pytest.skip('Requires working CUDA and CuPy')
    X=np.random.default_rng(11).normal(size=(8193,17))
    S=X[:32].copy();N=np.ones(32)
    # Estimated budget forces streaming, independently of free memory on a large GPU.
    for rows,budget in [('auto',None),(4096,None),('auto',(16<<20)+300000)]:
        r=dc.DenseCandidates(mode,block_rows=rows,budget_bytes=budget)
        ids=r.find(X,S,N,8,'repair')
        raw=np.sum(S*S,axis=1)-2*(X@S.T)
        np.testing.assert_array_equal(np.sort(ids,axis=1),np.sort(np.argsort(raw,axis=1)[:,:8],axis=1))
        assert r.stats['gemms']==r.stats['blocks_per_call']
        if budget:assert r.stats['input_strategy']=='stream'


def test_exhaustive_small_plans():
    # Compare the planner with an exhaustive search over sizes and cache strategies.
    for n in (1,19,33,83):
        for d,k in [(5,3),(16,32),(125,4)]:
            for mode in dc.MODES:
                base=(16<<20)+24*k*d+32*k
                scratch=64*k+32 if mode=='dense_rank' else 8*k
                for cap in ['auto', 7]:
                    for remaining in (0,500,2000,9000,48000,300000):
                        choices=[]
                        for r in range(1,1+(n if cap=='auto' else min(cap,n))):
                            for stream in [False,True]:
                                cost=r*scratch+(8*d*r if stream else 12*n*d)
                                if cost<=remaining:
                                    choices.append(((n+r-1)//r,stream,-r))
                        if not choices:
                            with pytest.raises(ResourceLimitError):
                                dc.plan_blocks(n,d,k,base+remaining,cap,mode)
                        else:
                            p=dc.plan_blocks(n,d,k,base+remaining,cap,mode)
                            assert min(choices)==(p['blocks_per_call'],p['input_strategy']=='stream',-p['block_rows'])


def test_reject_non_dense_block_cap():
    with pytest.raises(ValueError,match='gpu_block_rows'):
        RDAMeans(2,gpu_block_rows=4096).fit(np.eye(8))
    with pytest.raises(ValueError,match='gpu_block_rows'):
        RDAMeans(2,device='cuda',gpu_block_rows=4096).fit(sparse.eye(8,format='csr'))
