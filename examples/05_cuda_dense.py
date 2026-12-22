"""Fail fast when the public estimator cannot use the requested dense GPU modes."""
import numpy as np
import cupy as cp
from rda_means import RDAMeans, __version__
if cp.cuda.runtime.getDeviceCount() < 1: raise RuntimeError('CUDA required')
X=np.random.default_rng(17).normal(size=(800,32))
print('RDA',__version__,'CuPy',cp.__version__)
for mode in ('dense','dense_rank'):
    model=RDAMeans(16,init='random',backend='dense',device='cuda',gpu_mode=mode,
                   time_budget_ms=5000,n_threads=1,warmup=True).fit(X)
    report=model.get_execution_report()
    assert model.selected_device_=='cuda' and model.selected_mode_=='gpu_'+mode
    assert report['gpu_profile']['gemms']>0 and np.isfinite(model.cluster_centers_).all()
    np.testing.assert_array_equal(model.labels_,model.predict(X))
    print(mode, model.stage_, report['gpu_profile'],flush=True)
