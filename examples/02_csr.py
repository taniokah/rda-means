from scipy.sparse import random
from rda_means import RDAMeans

X = random(400, 64, density=0.1, format='csr', random_state=961501)
X.sum_duplicates(); X.sort_indices()
model = RDAMeans(n_clusters=8, random_state=961501, time_budget_ms=1000).fit(X)
print('CSR:', model.cluster_centers_.shape, 'MSE:', model.mse_, 'ms:', model.time_ms_)
