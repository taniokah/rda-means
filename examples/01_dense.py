from sklearn.datasets import load_digits
from rda_means import RDAMeans

X = load_digits().data / 16.0
model = RDAMeans(n_clusters=16, random_state=961501, time_budget_ms=1000).fit(X)
print('Dense:', model.cluster_centers_.shape, 'MSE:', model.mse_, 'ms:', model.time_ms_)
print('Predictions:', model.predict(X[:5]))
