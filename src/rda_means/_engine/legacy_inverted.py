"""Experimental CPU sparse inverted-index reconstruction of ConceptBase-style relocation.

This is NOT original JustSystems code. Nonnegative sparse vectors only; exact
all-cluster squared Euclidean winner (no ANN approximation), with no per-move
centroid or squared-norm reconstruction. The dynamic posting list stores S[j,h],
NOT c[j,h]=S[j,h]/n[j], so changing counts does not rewrite every posting.
"""
import time
import numpy as np
from numba import njit
from scipy import sparse

@njit
def _argmin_bias(b):
    idx = 0
    v = b[0]
    for j in range(1, b.size):
        if b[j] < v:
            v = b[j]
            idx = j
    return idx

@njit
def _initialize(indptr, indices, data, labels, k, d):
    n = labels.size
    counts = np.zeros(k, np.int64)
    S = np.zeros(d * k, np.float64)
    xn2 = np.zeros(n, np.float64)
    for i in range(n):
        j = labels[i]
        counts[j] += 1
        for p in range(indptr[i], indptr[i+1]):
            h = indices[p]
            v = data[p]
            S[h*k+j] += v
            xn2[i] += v*v
    Q = np.zeros(k, np.float64)
    for h in range(d):
        for j in range(k):
            t = S[h*k+j]
            Q[j] += t*t
    b = np.zeros(k, np.float64)
    for j in range(k):
        if counts[j] > 0:
            b[j] = Q[j] / (counts[j]*counts[j])
        else:
            b[j] = np.inf
    return S, counts, Q, b, xn2

@njit
def _index_from_sums(S, k, d):
    head = np.full(d, -1, np.int32)
    nex = np.full(d*k, -1, np.int32)
    prv = np.full(d*k, -1, np.int32)
    for h in range(d):
        for j in range(k):
            node = h*k+j
            if S[node] != 0.0:
                old = head[h]
                nex[node] = old
                if old >= 0:
                    prv[old] = node
                head[h] = node
    return head, nex, prv

@njit
def _posting_delta(h, j, vchange, k, S, head, nex, prv):
    """O(1) change to one coordinate, including insertion/deletion."""
    node = h*k+j
    old = S[node]
    new = old + vchange
    # Only near-cancellation from floating-point subtraction; nonnegative inputs.
    if abs(new) <= 1e-12:
        new = 0.0
    S[node] = new
    if old == 0.0 and new != 0.0:
        first = head[h]
        head[h] = node
        prv[node] = -1
        nex[node] = first
        if first >= 0:
            prv[first] = node
    elif old != 0.0 and new == 0.0:
        p = prv[node]
        q = nex[node]
        if p < 0:
            head[h] = q
        else:
            nex[p] = q
        if q >= 0:
            prv[q] = p
        nex[node] = -1
        prv[node] = -1

@njit
def _full_scan_epoch(indptr, indices, data, order, labels, S, counts, Q, b, xn2, k):
    """Sequential exact update + every centroid inner product (sparse row scan)."""
    moves = 0
    dots = 0
    scored = 0
    for t in range(order.size):
        i = order[t]
        src = labels[i]
        if counts[src] <= 1:
            continue
        scored += k
        best_j, best_sc, best_dot = -1, np.inf, 0.0
        src_dot = 0.0
        for j in range(k):
            dot = 0.0
            for p in range(indptr[i], indptr[i+1]):
                dot += data[p] * S[indices[p]*k+j]
                dots += 1
            if j == src:
                src_dot = dot
            score = b[j] - 2.0 * dot/counts[j]
            if score < best_sc - 1e-12 or (abs(score-best_sc) <= 1e-12 and j<best_j):
                best_sc = score
                best_j = j
                best_dot = dot
        if best_j == src:
            continue
        v2 = xn2[i]
        Q[src] += v2-2.0*src_dot
        Q[best_j] += v2+2.0*best_dot
        for p in range(indptr[i],indptr[i+1]):
            h, v = indices[p],data[p]
            psrc = h*k+src
            pdst = h*k+best_j
            S[psrc] -= v
            S[pdst] += v
            if abs(S[psrc]) <= 1e-12: S[psrc]=0.0
        counts[src] -= 1
        counts[best_j] += 1
        b[src] = Q[src]/(counts[src]*counts[src])
        b[best_j] = Q[best_j]/(counts[best_j]*counts[best_j])
        labels[i] = best_j
        moves += 1
    return moves,dots,scored

@njit
def _indexed_epoch(indptr, indices, data, order, labels, S, counts, Q, b, xn2,
                   k, head, nex, prv):
    """Exact search for nonnegative features: touched inner products plus global bias min.

    For nonnegative x and S, dot>=0. Thus min_j b_j is a valid fallback:
    touched candidates have true score <= their b_j; any untouched candidate
    has true score=b_j. The best true score occurs among touched or at min(b).
    """
    moves, postings_examined, candidates_scored = 0, 0, 0
    visited = np.zeros(k,np.int64)
    dots = np.zeros(k,np.float64)
    touched = np.empty(k,np.int32)
    timestamp = np.int64(0)
    min_j = _argmin_bias(b)
    for t in range(order.size):
        i = order[t]
        src = labels[i]
        if counts[src] <= 1:
            continue
        timestamp += 1
        ntouched = 0
        for p in range(indptr[i],indptr[i+1]):
            h, v = indices[p],data[p]
            node = head[h]
            while node >= 0:
                j = node - h*k
                if visited[j] != timestamp:
                    visited[j] = timestamp
                    touched[ntouched] = j
                    ntouched += 1
                    dots[j] = 0.0
                dots[j] += v * S[node]
                postings_examined += 1
                node = nex[node]
        best_j, best_score, best_dot = min_j, b[min_j], 0.0
        # The actual score for a touched cluster is always <= its bias.
        for a in range(ntouched):
            j = touched[a]
            dot = dots[j]
            score = b[j]-2.0*dot/counts[j]
            if score < best_score - 1e-12 or (abs(score-best_score) <= 1e-12 and j < best_j):
                best_j, best_score, best_dot = j,score,dot
        candidates_scored += ntouched + 1
        if best_j == src:
            continue
        src_dot = dots[src] if visited[src] == timestamp else 0.0
        if visited[best_j] != timestamp:
            best_dot = 0.0
        v2 = xn2[i]
        Q[src] += v2 - 2.0*src_dot
        Q[best_j] += v2 + 2.0*best_dot
        for p in range(indptr[i],indptr[i+1]):
            h, v = indices[p], data[p]
            _posting_delta(h,src,-v,k,S,head,nex,prv)
            _posting_delta(h,best_j,v,k,S,head,nex,prv)
        counts[src] -= 1
        counts[best_j] += 1
        b[src] = Q[src]/(counts[src]*counts[src])
        b[best_j] = Q[best_j]/(counts[best_j]*counts[best_j])
        labels[i] = best_j
        moves += 1
        # Recompute min only when the cached minimum may have been invalidated;
        # otherwise updates to only two b's suffice.
        if min_j == src or min_j == best_j:
            min_j = _argmin_bias(b)
        else:
            if b[src] < b[min_j] or (b[src]==b[min_j] and src < min_j):
                min_j = src
            if b[best_j] < b[min_j] or (b[best_j]==b[min_j] and best_j < min_j):
                min_j = best_j
    return moves,postings_examined,candidates_scored


def make_sparse_data(n=3000, ntest=500, d=4096, k=128, nnz=16, seed=116, n_topics=32):
    """Synthetic topic-oriented nonnegative sparse embeddings, 100% reproducible."""
    rng = np.random.default_rng(seed)
    vocab_topics=[]
    base_voc = np.arange(d)
    topic_size=min(128,max(nnz*3,d//max(1,4*n_topics)))
    for _ in range(n_topics):
        vocab_topics.append(rng.choice(base_voc,size=topic_size,replace=False))
    # Vary topic popularity, encourage nontrivial clusters.
    freqs=np.arange(1,n_topics+1,dtype=float)**(-0.75)
    freqs /= freqs.sum()
    assigned_topics=rng.choice(n_topics,size=n+ntest,p=freqs)
    indptr=np.arange(0,(n+ntest)*nnz+1,nnz,dtype=np.int32)
    indices=np.empty((n+ntest)*nnz,np.int32)
    vals=np.empty((n+ntest)*nnz,np.float64)
    for i,topic in enumerate(assigned_topics):
        # 75% topical features plus background features.
        n_top=min(nnz,int(np.ceil(nnz*.75)))
        picked=np.concatenate((rng.choice(vocab_topics[topic],n_top,replace=False),
                               rng.choice(d,nnz-n_top,replace=False)))
        # Merge potential duplicates to ensure true canonical CSR.
        weights=rng.lognormal(0.0,.4,nnz)
        # No duplicates in data structure after sum_duplicates below.
        indices[i*nnz:(i+1)*nnz]=picked
        vals[i*nnz:(i+1)*nnz]=weights
    X=sparse.csr_matrix((vals,indices,indptr),shape=(n+ntest,d),dtype=np.float64)
    X.sum_duplicates()
    X.sort_indices()
    # Unit L2 length, as in normalized retrieval vectors; nonnegative.
    norm=np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    X=sparse.diags(1.0/norm) @ X
    X=X.tocsr()
    X.sort_indices()
    return X[:n].copy(),X[n:].copy()


def make_dense_data(n=3000,ntest=500,d=32,k=64,seed=116):
    rng=np.random.default_rng(seed)
    centers=rng.normal(0,np.sqrt(2/3),(k,d))
    y=rng.integers(0,k,n+ntest)
    X=centers[y]+rng.normal(0,np.sqrt(1/3),(n+ntest,d))
    # signed inputs: indexed fast path not valid; skip inverted index.
    return X[:n],X[n:]


def common_start(X,k,seed):
    n,d=X.shape
    rng=np.random.default_rng(seed+7919)
    chosen=rng.choice(n,k,replace=False)
    cseed=X[chosen].toarray() if sparse.issparse(X) else X[chosen]
    # Compute initial nearest centroids with a common initialization.
    xx2=np.asarray(X.multiply(X).sum(axis=1)).ravel() if sparse.issparse(X) else (X*X).sum(axis=1)
    cross=np.asarray(X @ cseed.T)
    cost=xx2[:,None]+(cseed*cseed).sum(axis=1)[None,:]-2*cross
    labels=cost.argmin(axis=1).astype(np.int32)
    if np.unique(labels).size!=k:
        raise RuntimeError('Unexpected empty initial cluster; change seed')
    # The first centroid state is the mean of the prepared common partition.
    S=X.T @ sparse.csr_matrix((np.ones(n),(np.arange(n),labels)),shape=(n,k)) if sparse.issparse(X) else None
    if S is not None:
        c0=np.asarray(S.toarray()).T / np.bincount(labels,minlength=k)[:,None]
    else:
        c0=np.vstack([X[labels==j].mean(axis=0) for j in range(k)])
    return labels,c0


def mse_sparse(X,centroids):
    norms=np.asarray(X.multiply(X).sum(axis=1)).ravel()
    cdot=(centroids*centroids).sum(axis=1)
    dots=np.asarray(X @ centroids.T)
    return float(np.mean(np.min(norms[:,None]+cdot[None,:]-2*dots,axis=1)))


def benchmark_pair(X,Xtest,k,seed=116,epochs=6,validate=True):
    if not sparse.isspmatrix_csr(X): X=X.tocsr()
    if not X.has_sorted_indices: X.sort_indices()
    if np.any(X.data < 0): raise ValueError('Indexed path requires nonnegative features')
    n,d=X.shape
    if d*k>8_000_000:
        raise MemoryError(f'd*k={d*k} exceeds safety bound (8 million pairs). Lower K or D.')
    init_labels,c0=common_start(X,k,seed)
    S0,N0,Q0,b0,xn2=_initialize(X.indptr,X.indices,X.data,init_labels,k,d)
    if np.min(N0)<1: raise ValueError('empty initialization cluster')
    order_rng=np.random.default_rng(seed+33)
    orders=[order_rng.permutation(n).astype(np.int32) for _ in range(epochs)]
    # Compile beforehand; compilation is excluded from performance measurements.
    tiny_n=40; Xtiny=X[:tiny_n].copy(); labtiny=np.arange(tiny_n,dtype=np.int32)%min(k,4)
    Sx,Nx,Qx,bx,xx=_initialize(Xtiny.indptr,Xtiny.indices,Xtiny.data,labtiny,min(k,4),d)
    perm=np.arange(tiny_n,dtype=np.int32)
    _full_scan_epoch(Xtiny.indptr,Xtiny.indices,Xtiny.data,perm,labtiny.copy(),Sx.copy(),Nx.copy(),Qx.copy(),bx.copy(),xx.copy(),min(k,4))
    hd,nxt,prv=_index_from_sums(Sx,min(k,4),d)
    _indexed_epoch(Xtiny.indptr,Xtiny.indices,Xtiny.data,perm,labtiny.copy(),Sx.copy(),Nx.copy(),Qx.copy(),bx.copy(),xx.copy(),min(k,4),hd,nxt,prv)
    out=[]; final_states={}
    for name in ('Sequential/full-scan','Sequential/inverted-index'):
        S,N,Q,b=S0.copy(),N0.copy(),Q0.copy(),b0.copy()
        labels=init_labels.copy()
        index_build_sec=0.0
        if name.endswith('inverted-index'):
            st=time.perf_counter()
            head,nex,prv=_index_from_sums(S,k,d)
            index_build_sec=time.perf_counter()-st
        moves=0; time_train=0.0; access=0; candidates=0
        for ep,order in enumerate(orders,start=1):
            t=time.perf_counter()
            if name.endswith('full-scan'):
                moved,num,cand=_full_scan_epoch(X.indptr,X.indices,X.data,order,labels,S,N,Q,b,xn2,k)
            else:
                moved,num,cand=_indexed_epoch(X.indptr,X.indices,X.data,order,labels,S,N,Q,b,xn2,k,head,nex,prv)
            time_train+=time.perf_counter()-t
            access+=num
            candidates+=cand
            moves+=moved
            if moved==0: break
        C=(S.reshape(d,k).T/N[:,None]).copy()
        # Extra validation not counted in training.
        if validate:
            Strue=np.zeros_like(S)
            for i in range(n):
                for p in range(X.indptr[i],X.indptr[i+1]):
                    Strue[X.indices[p]*k+labels[i]]+=X.data[p]
            qtrue=(Strue.reshape(d,k)**2).sum(axis=0)
            if not np.allclose(S,Strue,atol=1e-9,rtol=1e-10):
                raise AssertionError(f'{name}: vector sums invalid')
            if not np.allclose(Q,qtrue,atol=1e-8,rtol=1e-8):
                raise AssertionError(f'{name}: incremental squared norms invalid')
            if name.endswith('inverted-index'):
                for h in range(d):
                    node=head[h]
                    seen=set()
                    while node>=0:
                        j=node-h*k
                        assert j not in seen and S[node]!=0
                        seen.add(j)
                        node=nex[node]
                    assert all((j in seen)==(S[h*k+j]!=0) for j in range(k))
        final_states[name]=(labels,S,N,Q,C)
        out.append(dict(method=name,epoch=ep,move_count=moves,train_sec=time_train,
                        index_build_sec=index_build_sec,total_sec=time_train+index_build_sec,
                        posting_visits=access,scored_candidates=candidates,
                        test_mse=mse_sparse(Xtest,C),train_mse=mse_sparse(X,C)))
    # Algebraically equivalent implementations should yield exactly the same partition.
    la=final_states['Sequential/full-scan'][0]
    lb=final_states['Sequential/inverted-index'][0]
    if validate and not np.array_equal(la,lb):
        idx=np.flatnonzero(la!=lb)
        raise AssertionError(f'Inverted index results differ from exhaustive scan: {len(idx)} labels, examples {idx[:8]}')
    return out,c0,init_labels
