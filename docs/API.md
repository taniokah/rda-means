# Python API

`RDAMeans(n_clusters=8, *, init='k-means++', random_state=961501, time_budget_ms=1000, n_threads=1, warmup=True, device='cpu', gpu_mode='index', parallel_mode='native')`

`fit(X, checkpoints=None)` returns the estimator. `X` is a finite two-dimensional numeric dense array or `scipy.sparse.csr_matrix` with sorted indices and no duplicate coordinates. `2 <= n_clusters <= n_samples`. Convert other sparse formats and call `sum_duplicates()` and `sort_indices()` before fitting. `predict(X)` returns nearest-centroid labels. The labels are not the internal sequential relocation assignments.

| Setting | Meaning |
|---|---|
| init | `random` or `k-means++` |
| random_state | seed used in the research implementation |
| time_budget_ms | fitting snapshot deadline in milliseconds |
| n_threads | thread limit; native mode does not parallelize sequential moves |
| warmup | default True; two 2-second warmups outside measured fit time |
| device | `cpu` or `cuda`; CUDA supports CSR only |
| gpu_mode | `index` or `both` for CSR hybrid CUDA (CuPy + compatible runtime) |
| parallel_mode | `native` or `indexed` (CPU CSR only; experimental) |

Attributes: `labels_`, `cluster_centers_`, `mse_` (SSE/n), `time_ms_` (measured selected snapshot), `checkpoints_`, and execution profiles `parallel_profile_`/`gpu_profile_` where applicable. `BudgetExceededError` is raised if no final trained snapshot fits the budget. JIT, warmup, validation and post-fit scoring are not included in `time_ms_`; this is not a hard wall-time limit. Dense CUDA and dense indexed CPU raise explicit errors. GPU modes are hybrid, not GPU-resident sequential relocation. Use independent processes for simultaneous experiments. Do not assume sklearn estimator cloning or all sklearn methods are supported.

## v0.4.1 automatic configuration

The original defaults above still apply. See [resource-aware configuration](AUTO_CONFIGURATION.md)
for opt-in automatic backend selection, three time policies, resource estimates,
and the execution report. The existing benchmark protocol continues to target
v0.4.0 and is not silently reinterpreted as a benchmark of automatic mode.
