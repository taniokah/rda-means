"""Shared untimed input construction, extracted from v0.3 gpu_p2_worker.data.
PCA/SVD are prepared separately by prepare.py for timed workers.
"""
from pathlib import Path
import numpy as np
import rda_datasets as ds

EXTRA_SCALE = ['gpu_dense_100k','gpu_dense_1m','gpu_csr_1m']

def data(name,seed,fixed_dir=None):
 if fixed_dir is not None and name in ('mnist_pca96_k64','20news_svd128_k32'):
  with np.load(Path(fixed_dir)/f'{name}_{seed}.npz',allow_pickle=False) as z:return z['X'],z['V'],z['T'],int(z['k'])
 if name=='gpu_csr_1m':return ds._sparse_mixture(1000000,4096,64,0.001,seed)
 if not name.startswith('gpu_dense_'):return ds.make_data(name,seed)
 n=100000 if name.endswith('100k') else 1000000;d=96;k=128;r=np.random.default_rng(seed);means=r.standard_normal((k,d),dtype=np.float32)*2
 def draw(n):return means[r.integers(k,size=n)]+r.standard_normal((n,d),dtype=np.float32)
 return draw(n),draw(10000),draw(10000),k
