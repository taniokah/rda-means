"""Public adapter over the frozen GPU-P2 Fix4 RDA CPU implementation."""
from contextlib import contextmanager
import threading
from time import perf_counter
import numpy as np
from scipy import sparse
import numba
from threadpoolctl import threadpool_limits
from ._engine.rda_matched_init_v157 import fit_rda
from ._engine.rda_sparse import score, _nearest

_LOCK = threading.RLock()

@contextmanager
def execution_context(threads):
    with _LOCK, threadpool_limits(limits=threads):
        previous = numba.get_num_threads()
        try:
            numba.set_num_threads(threads)
            yield
        finally:
            numba.set_num_threads(previous)

class BudgetExceededError(RuntimeError):
    """No trained snapshot was completed within the specified budget."""

class RDAMeans:
    """Time-budgeted RDA with CPU and explicit hybrid CUDA paths.

    warmup=True runs two 2-second warmup invocations outside fit timing, as in
    the research worker. Actual wall time may exceed the requested budget.
    Labels are nearest-centroid predictions, not internal relocation labels.
    Validation and post-fit prediction/scoring are outside kernel timing.
    """
    def __init__(self, n_clusters=8, *, init='k-means++', random_state=961501,
                 time_budget_ms=1000, n_threads=1, warmup=True, device="cpu", gpu_mode="index", parallel_mode="native",
                 gpu_block_rows='auto', gpu_budget_bytes=None, csr_index='auto'):
        self.n_clusters = n_clusters
        self.init = init
        self.random_state = random_state
        self.time_budget_ms = time_budget_ms
        self.n_threads = n_threads
        self.warmup = warmup
        self.device = device
        self.gpu_mode = gpu_mode
        self.parallel_mode = parallel_mode
        self.gpu_block_rows = gpu_block_rows
        self.gpu_budget_bytes = gpu_budget_bytes
        self.csr_index = csr_index

    def _input(self, X, *, training=False):
        if sparse.issparse(X):
            if not sparse.isspmatrix_csr(X):
                raise TypeError('Use scipy.sparse.csr_matrix for sparse input')
            if not X.has_canonical_format:
                raise ValueError('CSR input must be canonical (sorted, no duplicate indices)')
            values = X.data
        else:
            X = np.asarray(X)
            values = X
        if X.ndim != 2 or min(X.shape) < 1 or values.dtype.kind not in 'fiu' or not np.isfinite(values).all():
            raise ValueError('Expected a nonempty finite numeric matrix')
        if training and not 2 <= self.n_clusters <= X.shape[0]:
            raise ValueError('Require 2 <= n_clusters <= n_samples')
        return X

    def fit(self, X, *, checkpoints=None):
        for name in ('n_clusters', 'random_state', 'n_threads'):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
                raise TypeError(f'{name} must be an integer')
        if not 0 <= self.random_state < 2**32 or not 1 <= self.n_threads <= numba.config.NUMBA_NUM_THREADS:
            raise ValueError('Seed or thread count out of range')
        if self.init not in ('random','k-means++','kmeans++'):
            raise ValueError('init must be random or k-means++')
        X = self._input(X, training=True)
        if self.device not in ("cpu", "cuda") or self.gpu_mode not in ("index", "both", "dense", "dense_rank"):
            raise ValueError("device=cpu/cuda; gpu_mode=index/both/dense/dense_rank")
        if self.parallel_mode not in ("native", "indexed"):
            raise ValueError("parallel_mode=native/indexed")
        if self.parallel_mode == "indexed" and (self.device != "cpu" or not sparse.issparse(X)):
            raise NotImplementedError("Indexed CPU parallelism supports CSR on CPU only")
        if self.device == 'cuda' and (self.gpu_mode in ('dense','dense_rank')) == sparse.issparse(X):
            raise ValueError('Use dense/dense_rank for dense CUDA and index/both for CSR CUDA')
        request = getattr(self, 'csr_index', 'auto')
        if request not in ('auto','linked','packed'):
            raise ValueError('csr_index must be auto, linked or packed')
        self.csr_index_report_ = {}
        if not sparse.issparse(X):
            if request != 'auto':
                raise ValueError("Explicit csr_index requires the CSR backend")
        elif self.device != 'cpu' or self.parallel_mode != 'native':
            if request == 'packed':
                raise ValueError("csr_index='packed' requires native CPU execution")
            request = 'linked'
        budgets = tuple(sorted(set(map(float, checkpoints if checkpoints is not None else [self.time_budget_ms]))))
        if not budgets or not all(np.isfinite(b) and b > 0 for b in budgets):
            raise ValueError('Positive finite budgets required')
        kind = 'random' if self.init == 'random' else 'kmeans++'
        with execution_context(int(self.n_threads)):
            for key in ('cluster_centers_', 'labels_', 'inertia_', 'n_features_in_', 'time_ms_', 'stage_', 'mse_', 'checkpoints_'):
                self.__dict__.pop(key, None)
            self.gpu_profile_ = None
            self.parallel_profile_ = None
            patch = None
            ranker = None
            if self.device == 'cuda' and not sparse.issparse(X):
                from ._engine.dense_cuda import DenseCandidates
                ranker = DenseCandidates(self.gpu_mode, block_rows=self.gpu_block_rows, budget_bytes=self.gpu_budget_bytes)
            elif self.device == 'cuda':
                from ._engine import rda_v154_init_shared as engine
                from ._engine.rda_gpu_phase1 import GPUParallelPatch
                patch = GPUParallelPatch(engine, index_gpu=True, candidate_gpu=self.gpu_mode == 'both')
                if self.warmup:
                    patch.warmup()
            elif self.parallel_mode == "indexed":
                from ._engine import rda_v154_init_shared as engine
                from ._engine.rda_v1603_parallel import ParallelPatch
                patch = ParallelPatch(engine, self.n_threads)
            def run(bs):
                if ranker is not None:
                    ranker.reset()
                    try:
                        return fit_rda(X,self.n_clusters,self.random_state,kind,bs,ranker=ranker)
                    finally:
                        ranker.cp.cuda.get_current_stream().synchronize()
                if patch: patch.activate()
                try:
                    return fit_rda(X, self.n_clusters, self.random_state, kind, bs,
                                   csr_index=request, index_report=self.csr_index_report_)
                finally:
                    if patch:
                        patch.deactivate()
                        if self.device == "cuda": patch.cp.cuda.runtime.deviceSynchronize()
            if self.warmup:
                for _ in range(2):
                    run((2000.,))
            if patch: patch.reset()
            # Observe optimization duration only; do not change the kernel or its deadlines.
            optimization_start = perf_counter()
            try:
                states = run(budgets)
            finally:
                self.engine_optimization_ms_ = (perf_counter() - optimization_start) * 1000
                self.engine_deadline_ms_ = budgets[-1]
            if patch:
                if self.device == "cuda": self.gpu_profile_ = patch.report()
                else: self.parallel_profile_ = patch.report()
            if ranker is not None:
                self.gpu_profile_ = ranker.report()
            self.checkpoints_ = states
            s = states[budgets[-1]]
            if not s['ready'] or s['centers'] is None or s['time_ms'] > budgets[-1] + 1e-8:
                raise BudgetExceededError('No completed trained model at final deadline')
            self.cluster_centers_ = np.array(s['centers'], copy=True)
            self.labels_ = _nearest(X, self.cluster_centers_)
            self.mse_ = score(X, self.cluster_centers_)
            self.inertia_ = self.mse_ * X.shape[0]
            self.n_features_in_ = X.shape[1]
            self.time_ms_ = float(s['time_ms'])
            self.stage_ = s['stage']
        return self

    def predict(self, X):
        if not hasattr(self, 'cluster_centers_'):
            raise RuntimeError('Fit a model first')
        X = self._input(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Feature dimension mismatch')
        with execution_context(int(self.n_threads)):
            return _nearest(X, self.cluster_centers_)

# Preserve the frozen adapter above as the implementation used by the new facade.
from ._adapter import adapter as _resource_adapter
from ._auto import ResourceLimitError
RDAMeans = _resource_adapter(RDAMeans, BudgetExceededError, execution_context, score, _nearest)
