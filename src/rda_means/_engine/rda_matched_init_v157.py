import time, hashlib
import numpy as np
from scipy import sparse
from sklearn.cluster import kmeans_plusplus
from . import rda_v154_init_shared as rda_sparse
from .cbi_random_init_v150 import run_cbi

def shared_centers(X,k,seed,kind):
    """A single initializer and float32 centroid precision shared by ALL baselines.
    Return float64 values EXACTLY representable as float32; data stays in native storage.
    """
    if kind=='random':
        rng=np.random.default_rng(int(seed)*1129+43)
        idx=rng.choice(X.shape[0],k,replace=False)
        C=(X[idx].toarray() if sparse.issparse(X) else X[idx])
    elif kind=='kmeans++':
        C,_=kmeans_plusplus(X,n_clusters=k,random_state=int(seed),n_local_trials=None)
    else:raise ValueError('Use only random or kmeans++')
    return np.ascontiguousarray(C,dtype=np.float32).astype(np.float64)


def hash_centers(C):
    return hashlib.sha256(np.ascontiguousarray(C,dtype=np.float64).tobytes()).hexdigest()


def fit_rda(X,k,seed,kind,budgets,*,ranker=None,csr_index='linked',index_report=None):
    """Return RDA snapshots; initialization always INCLUDED in reported elapsed time."""
    if sparse.issparse(X):
        if not sparse.isspmatrix_csr(X):raise TypeError('RDA sparse requires CSR')
        snaps,_=rda_sparse.sparse_fit_path(X,k,seed,budgets=budgets,
                   start_kind='random_points' if kind=='random' else 'kmeans++',anneal=True,
                   csr_index=csr_index,index_report=index_report)
        return snaps
    # Dense: original v148 search core, common initial C0 chosen by same function.
    t0=time.perf_counter()
    C=shared_centers(X,k,seed,kind)
    initial_ms=(time.perf_counter()-t0)*1000.
    return run_cbi(np.ascontiguousarray(X),[np.ascontiguousarray(C,np.float32)],
                   [int(seed)*193],initial_ms,budgets=budgets,mode='one',ranker=ranker)

