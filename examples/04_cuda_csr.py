import cupy  # Install a CUDA-compatible CuPy build first; no silent CPU fallback.
from scipy.sparse import random
from rda_means import RDAMeans

assert cupy.cuda.runtime.getDeviceCount() >= 1
X = random(400, 64, density=0.1, format='csr', random_state=961501)
X.sum_duplicates(); X.sort_indices()
model = RDAMeans(n_clusters=8, device='cuda', gpu_mode='both', time_budget_ms=1000).fit(X)
print('CSR hybrid CUDA:', model.mse_, model.time_ms_, model.gpu_profile_)
