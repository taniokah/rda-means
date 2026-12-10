"""Dataset registry for CBI Journal v152.

Original source definitions are deliberately reused unedited:
- v151 reference_run_v147.ds for three previously benchmarked datasets
- v135 datasets_extended for the remaining original v135 suite

All source corpus downloads and representation learning are OUTSIDE model-fit timers.
No Validation/Test data enter fitted preprocessing or model selection.
"""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path
import numpy as np
from . import original_data as ORIGINAL_V151
from . import datasets_extended as V135
V135.connect_original(ORIGINAL_V151.make_data)

# Original v135 registry: 2 reference + 13 core + 3 scale = 18 unique conditions.
REFERENCE = ('digits_k16','gauss_n1200_d128_k32','gauss_n5000_d96_k64')
REAL_ADDITIONAL = ('mnist_pca96_k64','covtype_n50000_d54_k64','20news_svd128_k32')
GAUSSIAN_ADDITIONAL = tuple(x for x in V135.CORE if x.startswith('gauss_') and x not in REFERENCE)
SCALE = tuple(V135.SCALE)
# Different splits have both appeared in prior notebooks. Never merge identically named
# Digits benchmarks with incompatible split definitions.
DIGITS_V135_ALTERNATE = ('digits_k16_v135split',)
CORE = REFERENCE + GAUSSIAN_ADDITIONAL + REAL_ADDITIONAL
ALL = CORE + SCALE + DIGITS_V135_ALTERNATE
SMOKE = ('digits_k16','gauss_n1200_d128_k32','gauss_n5000_d96_k64')

SOURCES = {
 'digits_k16': 'sklearn.load_digits, v151/v135 benchmark_v135 70/15/15 stratified split',
 'digits_k16_v135split': 'sklearn.load_digits, v135 datasets_extended 70/15/15 split',
 'mnist_pca96_k64': 'OpenML mnist_784 v1; train-only randomized PCA 96',
 'covtype_n50000_d54_k64': 'UCI Covertype via sklearn.fetch_covtype; train-only StandardScaler',
 '20news_svd128_k32': '20 Newsgroups via sklearn.fetch_20newsgroups; train-only TF-IDF and SVD128'
}

def category(dataset: str)->str:
 if dataset.startswith('gauss_'):return 'synthetic'
 if dataset in SOURCES:return 'real'
 raise ValueError(dataset)

def make_data(dataset: str, seed: int):
 if dataset in REFERENCE:
  X,V,T,k=ORIGINAL_V151.make_data(dataset,seed)
 elif dataset=='digits_k16_v135split':
  X,V,T,k=V135._digits(seed)
 elif dataset in GAUSSIAN_ADDITIONAL or dataset in SCALE or dataset in REAL_ADDITIONAL:
  X,V,T,k=V135.make_data(dataset,seed)
 else: raise ValueError('Unknown dataset '+dataset)
 for z in (X,V,T):
  if z.ndim!=2 or not np.isfinite(z).all():raise AssertionError('Nonfinite/invalid data in '+dataset)
 if X.shape[1]!=V.shape[1] or X.shape[1]!=T.shape[1]:raise AssertionError('dim mismatch')
 if len(X)<k:raise AssertionError('n<k')
 return tuple(np.ascontiguousarray(z, dtype=np.float32) for z in (X,V,T))+(int(k),)

def sha_array(z):
 h=hashlib.sha256();h.update(str((z.shape,z.dtype.str)).encode());h.update(memoryview(np.ascontiguousarray(z)).cast('B'))
 return h.hexdigest()

def manifest_entry(ds,seed,arrays):
 X,V,T,k=arrays
 return dict(dataset=ds,seed=int(seed),source=SOURCES.get(ds,'Deterministic Gaussian generator in v135 or reference v151'),
  kind=category(ds),n_train=len(X),n_val=len(V),n_test=len(T),dim=X.shape[1],k=k,
  train_sha256=sha_array(X),val_sha256=sha_array(V),test_sha256=sha_array(T))

def prefetch_real(cache_dir: str, detailed=False):
 """Fetch each underlying real corpus into a user-controlled Colab Drive cache.

    Do NOT redistribute original text/images in the results/code ZIP.
    Cache is persisted by scikit-learn in cache_dir.
 """
 from sklearn.datasets import load_digits, fetch_openml, fetch_covtype, fetch_20newsgroups
 cache_dir=str(Path(cache_dir).resolve());Path(cache_dir).mkdir(parents=True,exist_ok=True)
 os.environ['SCIKIT_LEARN_DATA']=cache_dir
 status=[]
 def attempt(name,fn):
  try:
   info=fn();status.append(dict(dataset=name,status='ok',info=str(info)))
  except Exception as e:
   status.append(dict(dataset=name,status='failed',info=f'{type(e).__name__}: {e}'))
 attempt('digits',lambda:load_digits().data.shape)
 attempt('mnist_784_v1_OpenML',lambda: fetch_openml('mnist_784',version=1,as_frame=False,data_home=cache_dir).data.shape)
 attempt('Covertype',lambda:fetch_covtype(data_home=cache_dir).data.shape)
 attempt('20 Newsgroups',lambda:len(fetch_20newsgroups(subset='all',remove=('headers','footers','quotes'),data_home=cache_dir).data))
 return status
