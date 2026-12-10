"""v135 frozen-algorithm additional datasets, deterministic per-seed splits.

Returns (train, validation, test, number_of_clusters) as contiguous float32.
All preprocessing is common to all methods and excluded from the fitting timer.
Real-world data are downloaded at runtime from original data providers and NOT bundled.
"""
from __future__ import annotations
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REFERENCE = ('gauss_n5000_d96_k64', 'gauss_n1200_d128_k32')
# Core: 9 novel synthetic + 4 real; references are optionally included for continuity.
CORE = (
  'gauss_n2000_d32_k16',
  'gauss_n10000_d32_k32',
  'gauss_n10000_d128_k64',
  'gauss_n20000_d96_k128',
  'gauss_aniso_n5000_d96_k64',
  'gauss_imbal_n5000_d96_k64',
  'gauss_overlap_n5000_d96_k64',
  'gauss_outlier_n5000_d96_k64',
  'gauss_n10000_d96_k256',
  'digits_k16',
  'mnist_pca96_k64',
  'covtype_n50000_d54_k64',
  '20news_svd128_k32',
)
SCALE = (
  'gauss_n100000_d32_k64',
  'gauss_n100000_d96_k256',
  'gauss_n1000000_d32_k64',
)
# Broad final confirm is intentionally separate from cost-intensive scale.
SMOKE = ('gauss_n2000_d32_k16','gauss_aniso_n5000_d96_k64','digits_k16')
ALL = REFERENCE + CORE + SCALE

SPECS = {
 'gauss_n2000_d32_k16': (2000,32,16,'standard'),
 'gauss_n10000_d32_k32': (10000,32,32,'standard'),
 'gauss_n10000_d128_k64': (10000,128,64,'standard'),
 'gauss_n20000_d96_k128': (20000,96,128,'standard'),
 'gauss_aniso_n5000_d96_k64': (5000,96,64,'aniso'),
 'gauss_imbal_n5000_d96_k64': (5000,96,64,'imbal'),
 'gauss_overlap_n5000_d96_k64': (5000,96,64,'overlap'),
 'gauss_outlier_n5000_d96_k64': (5000,96,64,'outlier'),
 'gauss_n10000_d96_k256': (10000,96,256,'standard'),
 'gauss_n100000_d32_k64': (100000,32,64,'standard'),
 'gauss_n100000_d96_k256': (100000,96,256,'standard'),
 'gauss_n1000000_d32_k64': (1000000,32,64,'standard'),
}

def _fixed_float32(x):
    return np.ascontiguousarray(x,dtype=np.float32)

def _gauss(n,d,k,mode,seed):
    rg=np.random.default_rng(seed+9127)
    nv=max(100,n//4)
    components=max(10,int(1.35*k))
    center_scale=1.2*np.sqrt(32/d)
    if mode=='overlap':center_scale*=0.35
    mu=rg.normal(0,center_scale,size=(components,d))
    alpha=0.15 if mode=='imbal' else 3.0
    weights=rg.dirichlet(np.full(components,alpha))
    labs=rg.choice(components,size=n+2*nv,p=weights)
    # Generate one split at a time to avoid a 1.5M x D float64 temporary.
    if mode=='aniso':
        scales=np.clip(rg.lognormal(mean=-0.1,sigma=0.65,size=(components,d)),0.25,3.0)
    else:
        scales=None
    def draw(indices):
        a=mu[indices].astype(np.float32,copy=True)
        if scales is None:
            a+=rg.normal(0,1.05,size=a.shape).astype(np.float32)
        else:
            a+=(rg.normal(0,1.05,size=a.shape)*scales[indices]).astype(np.float32)
        if mode=='outlier':
            mask=rg.random(len(a))<0.02
            a[mask]+=rg.normal(0,6.0,size=(int(mask.sum()),d)).astype(np.float32)
        return _fixed_float32(a)
    x=draw(labs[:n]);v=draw(labs[n:n+nv]);t=draw(labs[n+nv:])
    return x,v,t,k

def _digits(seed):
    from sklearn.datasets import load_digits
    z=load_digits()
    a,b,y0,y1=train_test_split(z.data,z.target,test_size=0.30,
                               stratify=z.target,random_state=seed)
    v,t,_,_=train_test_split(b,y1,test_size=0.5,stratify=y1,random_state=seed+1)
    return _fixed_float32(a/16.0),_fixed_float32(v/16.0),_fixed_float32(t/16.0),16

def _mnist(seed):
    """MNIST, seeded 20k/5k/5k split and train-fitted 96D PCA.

    OpenML download is cached by sklearn; original pixel data are not bundled.
    """
    from sklearn.datasets import fetch_openml
    from sklearn.decomposition import PCA
    z=fetch_openml('mnist_784',version=1,as_frame=False)
    X=np.asarray(z.data,dtype=np.float32)
    rg=np.random.default_rng(seed)
    ids=rg.choice(len(X),size=30000,replace=False)
    tr=X[ids[:20000]]/255.;va=X[ids[20000:25000]]/255.;te=X[ids[25000:]]/255.
    pca=PCA(n_components=96,svd_solver='randomized',random_state=seed)
    tr=pca.fit_transform(tr)
    return _fixed_float32(tr),_fixed_float32(pca.transform(va)),_fixed_float32(pca.transform(te)),64

def _covtype(seed):
    from sklearn.datasets import fetch_covtype
    z=fetch_covtype()  # downloads once into sklearn's cache
    rg=np.random.default_rng(seed)
    ids=rg.choice(len(z.data),size=75000,replace=False)
    ix=ids[:50000]; iv=ids[50000:62500];it=ids[62500:]
    tr=np.asarray(z.data[ix],dtype=np.float32)
    va=np.asarray(z.data[iv],dtype=np.float32)
    te=np.asarray(z.data[it],dtype=np.float32)
    scale=StandardScaler().fit(tr)
    return _fixed_float32(scale.transform(tr)),_fixed_float32(scale.transform(va)),_fixed_float32(scale.transform(te)),64

def _news(seed):
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    z=fetch_20newsgroups(subset='all',remove=('headers','footers','quotes'))
    ids=np.arange(len(z.data))
    train_ids,other,_,_=train_test_split(ids,z.target,test_size=0.30,
                                         stratify=z.target,random_state=seed)
    val_ids,test_ids,_,_=train_test_split(other,z.target[other],test_size=0.5,
                                          stratify=z.target[other],random_state=seed+1)
    v=TfidfVectorizer(stop_words='english',min_df=3,max_features=20000,
                       dtype=np.float32,sublinear_tf=True)
    x=v.fit_transform([z.data[int(i)] for i in train_ids])
    va=v.transform([z.data[int(i)] for i in val_ids])
    te=v.transform([z.data[int(i)] for i in test_ids])
    # SVD fitted ONLY on train; this is dense reduced document vectors,
    # NOT a native sparse-vector benchmark.
    svd=TruncatedSVD(n_components=128,n_iter=5,random_state=seed)
    x=svd.fit_transform(x)
    return _fixed_float32(x),_fixed_float32(svd.transform(va)),_fixed_float32(svd.transform(te)),32

def make_data(dataset,seed):
    if dataset in REFERENCE:
        # Preserve the original v135 distributions byte-for-byte for continuity.
        from .original_data import make_data as original
        # The runner captures the original function before monkey-patching.
        return ORIGINAL_MAKE_DATA(dataset,seed)
    if dataset in SPECS:
        return _gauss(*SPECS[dataset],seed)
    if dataset=='digits_k16':return _digits(seed)
    if dataset=='mnist_pca96_k64':return _mnist(seed)
    if dataset=='covtype_n50000_d54_k64':return _covtype(seed)
    if dataset=='20news_svd128_k32':return _news(seed)
    raise ValueError(f'Unknown dataset: {dataset}')

ORIGINAL_MAKE_DATA=None

def connect_original(old_make_data):
    global ORIGINAL_MAKE_DATA
    ORIGINAL_MAKE_DATA=old_make_data
