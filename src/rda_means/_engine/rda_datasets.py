"""Deterministic dense and native CSR benchmark datasets.
No train/val/test leakage: TF-IDF is fitted on TRAIN text only.
Dataset preparation (shared between methods) is outside fit timer.
"""
import hashlib, os
import numpy as np
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from . import journal_data

DENSE = tuple(dict.fromkeys(tuple(journal_data.CORE) + tuple(journal_data.SCALE)))
SPARSE = ('topical_small','topical_mid','topical_very_sparse',
          'csr_n4000_d512_k16_p01', 'csr_n20000_d2048_k64_p002',
          'csr_n100000_d4096_k64_p001','20news_tfidf20k_k32',
          'rcv1_csr_n100000_k64', 'rcv1_csr_full_k64')
ALL = DENSE + SPARSE
SMOKE = ('digits_k16','gauss_n1200_d128_k32','csr_n4000_d512_k16_p01','topical_small')
# The broad pilot/holdout covers every v152 core dataset plus native CSR.
PILOT = tuple(journal_data.CORE) + ('topical_small','topical_mid','topical_very_sparse',
                                   'csr_n4000_d512_k16_p01',
                                   'csr_n20000_d2048_k64_p002',
                                   '20news_tfidf20k_k32')
SCALE = tuple(journal_data.SCALE) + ('csr_n100000_d4096_k64_p001',
    'rcv1_csr_n100000_k64','rcv1_csr_full_k64')

SYNTH_SPARSE={
 'csr_n4000_d512_k16_p01': (4000,512,16,0.01),
 'csr_n20000_d2048_k64_p002': (20000,2048,64,0.002),
 'csr_n100000_d4096_k64_p001':(100000,4096,64,0.001),
}

def _sparse_mixture(n,d,k,p,seed):
    rng=np.random.default_rng(seed+7373)
    # Shared cluster-defining feature prototypes (global for Train/Val/Test).
    signatures=[rng.choice(d,size=3,replace=False) for _ in range(k)]
    def draw(m):
        labels=rng.integers(0,k,size=m)
        ne=max(1,int(round(p*d)))
        nn=m*(ne+3)
        indptr=np.arange(m+1,dtype=np.int64)*(ne+3)
        inds=np.empty(nn,np.int32);vals=np.empty(nn,np.float64)
        for i in range(m):
            lo=i*(ne+3);mid=lo+ne
            inds[lo:mid]=rng.integers(0,d,size=ne)
            vals[lo:mid]=rng.normal(0.,.5,size=ne)
            inds[mid:mid+3]=signatures[labels[i]]
            vals[mid:mid+3]=rng.normal(2.0,.25,size=3)
        M=sparse.csr_matrix((vals,inds,indptr),shape=(m,d));M.sum_duplicates();M.sort_indices()
        return M
    return draw(n),draw(max(100,n//4)),draw(max(100,n//4)),k

# Historical v9J nonnegative text-style CSR benchmark, now included as native CSR.
# Data construction is model-independent; the sparse format is retained.
TOPICAL={
 'topical_small':(4000,512,16,8,16),
 'topical_mid':(10000,4096,64,16,32),
 'topical_very_sparse':(10000,4096,32,6,32),
}
def _topical(dataset,seed):
    from sklearn.preprocessing import normalize
    n,d,k,nnz,topics=TOPICAL[dataset]
    nt=max(1000,n//2)
    rg=np.random.default_rng(seed)
    total=n+nt
    n_topic=min(nnz,max(1,int(np.ceil(nnz*.75))))
    width=min(d,max(128,nnz*5))
    pools=np.vstack([rg.choice(d,width,replace=False) for _ in range(topics)]).astype(np.int32)
    popularity=np.arange(1,topics+1,dtype=np.float64)**(-.75)
    popularity/=popularity.sum()
    topic_ids=rg.choice(topics,size=total,p=popularity)
    indptr=np.arange(0,(total+1)*nnz,nnz,dtype=np.int64)
    indices=np.empty(total*nnz,dtype=np.int32)
    values=np.empty(total*nnz,dtype=np.float32)
    for start in range(0,total,20000):
        end=min(total,start+20000);rows=end-start
        block=np.empty((rows,nnz),dtype=np.int32)
        block[:,:n_topic]=pools[topic_ids[start:end,None],rg.integers(width,size=(rows,n_topic))]
        if nnz>n_topic:
            block[:,n_topic:]=rg.integers(d,size=(rows,nnz-n_topic))
        indices[start*nnz:end*nnz]=block.ravel()
        values[start*nnz:end*nnz]=rg.lognormal(0,.4,size=(rows,nnz)).astype(np.float32).ravel()
    X=sparse.csr_matrix((values,indices,indptr),shape=(total,d),dtype=np.float32)
    X.sum_duplicates();X.sort_indices()
    normalize(X,norm='l2',copy=False)
    Z=X[:n].copy().tocsr()
    D=X[n:].copy().tocsr()
    return Z,D[:D.shape[0]//2].copy(),D[D.shape[0]//2:].copy(),k

def _news(seed):
    from sklearn.datasets import fetch_20newsgroups
    corpus=fetch_20newsgroups(subset='all',remove=('headers','footers','quotes'))
    ids=np.arange(len(corpus.data))
    tr,other,_,_=train_test_split(ids,corpus.target,test_size=.3,
                                   stratify=corpus.target,random_state=seed)
    va,te,_,_=train_test_split(other,corpus.target[other],test_size=.5,
                               stratify=corpus.target[other],random_state=seed+1)
    tf=TfidfVectorizer(stop_words='english',min_df=3,max_features=20000,
                       dtype=np.float64,sublinear_tf=True)
    X=tf.fit_transform([corpus.data[int(i)] for i in tr])
    V=tf.transform([corpus.data[int(i)] for i in va])
    T=tf.transform([corpus.data[int(i)] for i in te])
    return X.tocsr(),V.tocsr(),T.tocsr(),32

def _rcv(seed,full):
    from sklearn.datasets import fetch_rcv1
    ds=fetch_rcv1(shuffle=False)
    rg=np.random.default_rng(seed)
    ids=rg.permutation(ds.data.shape[0]); n=ds.data.shape[0] if full else 100000
    ids=ids[:n]
    a=int(n*.7);b=int(n*.85)
    return ds.data[ids[:a]].astype(np.float64).tocsr(),ds.data[ids[a:b]].astype(np.float64).tocsr(),ds.data[ids[b:]].astype(np.float64).tocsr(),64

def make_data(dataset,seed):
    if dataset in DENSE:return journal_data.make_data(dataset,seed)
    if dataset in TOPICAL:return _topical(dataset,seed)
    if dataset in SYNTH_SPARSE:return _sparse_mixture(*SYNTH_SPARSE[dataset],seed)
    if dataset=='20news_tfidf20k_k32':return _news(seed)
    if dataset.startswith('rcv1_csr_'):return _rcv(seed,full=('full' in dataset))
    raise ValueError(dataset)

def sha_data(X):
    h=hashlib.sha256()
    h.update(str((X.shape,str(X.dtype),'csr' if sparse.issparse(X) else 'dense')).encode())
    if sparse.issparse(X):
        X=X.tocsr()
        for a in (X.indptr,X.indices,X.data):h.update(np.ascontiguousarray(a).view(np.uint8).tobytes())
    else:h.update(np.ascontiguousarray(X).view(np.uint8).tobytes())
    return h.hexdigest()
