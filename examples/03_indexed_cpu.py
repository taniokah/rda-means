from scipy.sparse import random
from rda_means import RDAMeans

X = random(400, 64, density=0.1, format='csr', random_state=961501)
X.sum_duplicates(); X.sort_indices()
model = RDAMeans(n_clusters=8, n_threads=2, parallel_mode='indexed', time_budget_ms=1000).fit(X)
print('CSR indexed CPU:', model.mse_, model.time_ms_, model.parallel_profile_)
