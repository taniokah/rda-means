"""Per-fit dense candidate computation. CPU owns the mutable partition.

dense: device matrix products, original host selection.
dense_rank: also select nearest IDs for initial and deterministic sweep phases
on device. Stochastic proposals retain the exact host partitioning convention.
"""
from time import perf_counter
import numpy as np

from .block_plan import check_rows, estimate_bytes, gpu_budget, plan_blocks
from .._auto import ResourceLimitError

MODES = ('dense', 'dense_rank')


def is_device_oom(cp, error):
    cls = getattr(getattr(cp.cuda, 'memory', None), 'OutOfMemoryError', None)
    if cls is not None and isinstance(error, cls):
        return True
    runtime = cp.cuda.runtime
    cls = getattr(runtime, 'CUDARuntimeError', None)
    return (cls is not None and isinstance(error, cls)
            and getattr(error, 'status', None) == getattr(runtime, 'errorMemoryAllocation', 2))


def host_top(scores, q):
    k = scores.shape[1]
    if q >= k:
        return np.ascontiguousarray(np.argsort(scores, axis=1), np.int32)
    return np.ascontiguousarray(np.argpartition(scores, q-1, axis=1)[:, :q], np.int32)

class DenseCandidates:
    def __init__(self, mode, *, block_rows='auto', budget_bytes=None):
        self.requested_rows = check_rows(block_rows)
        self.budget_bytes = budget_bytes
        if mode not in MODES:
            raise ValueError('Expected dense or dense_rank')
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError('Dense GPU requested but no CUDA device found')
        self.cp = cp
        self.mode = mode
        self.reset()

    def reset(self):
        self.cache = {}
        self.shape = None
        self.stats = dict(mode='gpu_'+self.mode, calls=0, gemms=0, ranked_rows=0,
                          h2d_bytes=0, d2h_bytes=0, input_uploads=0, candidate_ms=0.,
                          cpu_tie_rows=0, stages={}, block_rows=None,
                          requested_block_rows=self.requested_rows, oom_retries=0,
                          completed_blocks=0)

    def report(self):
        return {**self.stats, 'stages':dict(self.stats['stages'])}

    def _put(self, a):
        result = self.cp.asarray(a, order='C')
        self.stats['h2d_bytes'] += int(a.nbytes)
        return result

    def _get(self, a):
        result = self.cp.asnumpy(a)
        self.stats['d2h_bytes'] += int(a.nbytes)
        return result

    def _input(self, X):
        # A new solver call starts with an empty cache, including after warmup.
        key = X.dtype.str
        entry = self.cache.get(key)
        if entry is None or entry[0] is not X:
            self.cache.pop(key, None)
            entry = None
            entry = (X, self._put(X))
            self.cache[key] = entry
            self.stats['input_uploads'] += 1
        return entry[1]

    def initial(self, X, C):
        return self._search(X, C, 1, 'initial')[:, 0].copy()

    def find(self, X, S, N, q, stage):
        C = np.ascontiguousarray(S / N[:, None], dtype=X.dtype)
        return self._search(X, C, q, stage)

    def _search(self, X, C, q, stage):
        t = perf_counter()
        cp = self.cp
        n, k = len(X), len(C)
        if not 1 <= q <= k or X.dtype != C.dtype:
            raise ValueError('Inconsistent candidate shape or precision')
        meta = stage == 'proposal'
        ranked = self.mode == 'dense_rank' and stage in ('greedy','repair','initial')
        result = np.empty((n, q), np.int32)
        margins = np.empty(n, np.float64) if meta else None
        # Match the reduction used in each original host phase.
        norms = (np.sum(C*C, axis=1) if stage in ('energy','repair')
                 else np.einsum('ij,ij->i', C, C))
        st = self.stats
        shape = (n, X.shape[1], k)
        if self.shape != shape:
            self.cache.clear()
            self.shape = None
            budget = self.budget_bytes
            if budget is None:
                free, _ = cp.cuda.runtime.memGetInfo()
                budget, _ = gpu_budget(cp, free)
            st.update(plan_blocks(*shape, budget, self.requested_rows, self.mode))
            self.shape = shape

        # One pair of centers/norms per call. Never retry unrelated GPU errors.
        while True:
            try:
                cd, nd = self._put(C), self._put(norms)
                break
            except Exception as exc:
                if not is_device_oom(cp, exc):
                    raise
                if not self.cache:
                    raise ResourceLimitError('Not enough GPU memory for centers') from exc
                self._reduce(stream_only=True)

        lo = 0
        while lo < n:
            hi = min(n, lo + st['block_rows'])
            try:
                self._tile(X, cd, nd, lo, hi, q, stage, ranked, result, margins)
            except Exception as exc:
                if not is_device_oom(cp, exc):
                    raise
                # The tile has no mutable solver state. Retry only this offset.
                self._reduce(stream_only=st['input_strategy']=='resident')
                continue
            lo = hi
            st['completed_blocks'] += 1
        st['calls'] += 1
        st['ranked_rows'] += n if ranked else 0
        st['stages'][stage] = st['stages'].get(stage,0)+1
        st['candidate_ms'] += (perf_counter()-t)*1000
        return (result, margins) if meta else result

    def _reduce(self, *, stream_only):
        st = self.stats
        if stream_only:
            self.cache.clear()
            cap = st['block_rows']
        else:
            cap = st['block_rows'] // 2
        if cap < 1:
            raise ResourceLimitError('GPU allocation failed even at one row')
        st.update(plan_blocks(*self.shape, st['vram_budget_bytes'], cap,
                              self.mode, stream_only=True))
        st['oom_retries'] += 1

    def _tile(self, X, cd, nd, lo, hi, q, stage, ranked, result, margins):
        # Keep temporary arrays local. Return before allocating the next tile.
        st, cp, k = self.stats, self.cp, len(cd)
        meta = stage == 'proposal'
        if st['input_strategy'] == 'stream':
            xd = self._put(X[lo:hi])
            st['input_uploads'] += 1
        else:
            xd = self._input(X)[lo:hi]
        score = xd @ cd.T
        score *= -2.
        score += nd[None, :]
        st['gemms'] += 1
        if ranked and stage == 'initial':
            result[lo:hi, 0] = self._get(cp.argmin(score, axis=1).astype(cp.int32))
        elif ranked:
            # Fetch one more rank to detect cutoff ties. For tied rows
            # replay the CPU convention using the actual device scores.
            width = min(q+1, k)
            ids = cp.ascontiguousarray(cp.argsort(score, axis=1)[:, :width])
            selected = cp.take_along_axis(score, ids, axis=1)
            tied = cp.any(selected[:,1:] == selected[:,:-1], axis=1)
            block = self._get(cp.ascontiguousarray(ids[:,:q], dtype=cp.int32))
            rows = np.flatnonzero(self._get(tied))
            if rows.size:
                block[rows] = host_top(self._get(score[self._put(rows)]), q)
                st['cpu_tie_rows'] += int(rows.size)
            result[lo:hi] = block
        else:
            a = self._get(score)
            if stage == 'initial':
                result[lo:hi,0] = np.argmin(a,axis=1)
            else:
                result[lo:hi] = host_top(a,q)
            if meta:
                two = np.partition(a,1,axis=1)[:,:2]
                margins[lo:hi] = two[:,1]-two[:,0]
