import numpy as np
import pytest
from scipy import sparse
from rda_means import RDAMeans, BudgetExceededError
from rda_means._engine.rda_v154_init_shared import validate_exact_sparse
from rda_means._engine.rda_matched_init_v157 import shared_centers, hash_centers

def test_sparse_exact_delta():
    validate_exact_sparse()

@pytest.mark.parametrize('csr', [False, True])
@pytest.mark.parametrize('init', ['random','k-means++'])
def test_fit(csr, init):
    rng = np.random.default_rng(961501)
    X = rng.normal(size=(180,12)); X[abs(X)<1] = 0
    if csr: X = sparse.csr_matrix(X)
    before = X.copy()
    m = RDAMeans(6, init=init, time_budget_ms=100, warmup=True).fit(X, checkpoints=(5,50,100))
    assert m.cluster_centers_.shape == (6,12)
    assert np.array_equal(m.labels_, m.predict(X))
    assert np.isfinite(m.mse_) and m.time_ms_ <= 100 + 1e-8
    assert all(not s['ready'] or s['time_ms'] <= b+1e-8 for b,s in m.checkpoints_.items())
    if csr: assert (X != before).nnz == 0
    else: assert np.array_equal(X,before)

def test_seed_repeat():
    X=np.arange(80,dtype=float).reshape(20,4)
    for kind in ('random','kmeans++'):
        assert hash_centers(shared_centers(X,3,961501,kind)) == hash_centers(shared_centers(X,3,961501,kind))

def test_invalid_input():
    with pytest.raises(ValueError): RDAMeans(2).fit([[1,2],[3,float('nan')]])
    with pytest.raises(TypeError): RDAMeans(2).fit(sparse.coo_matrix(np.eye(3)))

def test_timeout():
    X=np.arange(80,dtype=float).reshape(20,4)
    with pytest.raises(BudgetExceededError): RDAMeans(3,time_budget_ms=1e-8,warmup=False).fit(X)

def test_parallel_csr():
    import numba
    if numba.config.NUMBA_NUM_THREADS < 2: pytest.skip('2 CPU threads required')
    # A 12-column index can finish on one TBB worker before another
    # receives work. Exercise a wide CSR index with ~12 entries per row.
    X=sparse.random(180,4096,density=12/4096,format='csr',random_state=961501)
    m=RDAMeans(6,parallel_mode='indexed',n_threads=2,time_budget_ms=500,warmup=True).fit(X)
    assert m.parallel_profile_['parallel_index_calls']>0
    assert len(m.parallel_profile_['index_unique_worker_ids'])>1
    assert np.isfinite(m.mse_)

def test_dense_cuda_requires_device(monkeypatch):
    from rda_means import _auto, ResourceLimitError
    monkeypatch.setattr(_auto, 'gpu_available', lambda: (None, None))
    with pytest.raises(ResourceLimitError, match='CUDA requested'):
        RDAMeans(2, device='cuda').fit(np.eye(5))

def test_parallel_dense_rejected():
    with pytest.raises(NotImplementedError):RDAMeans(2,parallel_mode='indexed').fit(np.eye(5))
