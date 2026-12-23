# Python API

`RDAMeans(n_clusters=8, *, init='k-means++', random_state=961501, time_budget_ms=1000, n_threads=1, warmup=True, device='cpu', gpu_mode='index', parallel_mode='native', backend='native', max_threads=None, max_memory_mb=None, max_gpu_memory_mb=None, policy='balanced', max_time_budget_ms=60000, gpu_block_rows='auto', csr_index='auto')`

`fit(X, checkpoints=None)` returns the estimator. `X` is a finite two-dimensional numeric dense array or `scipy.sparse.csr_matrix` with sorted indices and no duplicate coordinates. `2 <= n_clusters <= n_samples`. Convert other sparse formats and call `sum_duplicates()` and `sort_indices()` before fitting. `predict(X)` returns nearest-centroid labels. The labels are not the internal sequential relocation assignments.

| Setting | Meaning |
|---|---|
| init | `random` or `k-means++` |
| random_state | seed used in the research implementation |
| time_budget_ms | fitting snapshot deadline in milliseconds |
| n_threads | thread limit; native mode does not parallelize sequential moves |
| warmup | default True; two 2-second warmups outside measured fit time |
| device | `cpu` (default), `auto` (CPU preferred), `cuda` or `gpu` for explicit GPU use |
| gpu_mode | `index` or `both` for CSR. For dense input choose `dense` or `dense_rank`. Native dense CUDA with the default index setting selects dense scoring. CuPy and a compatible runtime are required. |
| gpu_block_rows | Dense CUDA only. Use `auto` or a positive integer upper bound. |
| parallel_mode | `native` or `indexed` (CPU CSR only; experimental) |

Attributes: `labels_`, `cluster_centers_`, `mse_` (SSE/n), `time_ms_` (measured selected snapshot), `checkpoints_`, and execution profiles `parallel_profile_`/`gpu_profile_` where applicable. `BudgetExceededError` is raised if no final trained snapshot fits the budget. JIT, warmup, validation and post-fit scoring are not included in `time_ms_`; this is not a hard wall-time limit. Dense indexed CPU is unsupported. GPU modes are hybrid, not GPU-resident sequential relocation. Use independent processes for simultaneous experiments. Do not assume sklearn estimator cloning or all sklearn methods are supported.

## CPU CSR index

The `csr_index` options are `auto` (default), `linked` and `packed`. Automatic index selection runs even with the default `backend="native"`. For nonnegative native CPU CSR, it uses packed postings when `n_clusters >= 128`. Lower counts and signed inputs use linked postings. The CUDA and indexed CPU parallel CSR implementations retain linked postings. Explicit packed requests require nonnegative CPU CSR and `parallel_mode="native"`. Both explicit index choices require a CSR backend. To force the representation, use `backend="csr"` as well. Dense fits with automatic index selection have `selected_csr_index_ = None`.

Inspect `selected_csr_index_` and `get_execution_report()` fields `requested_csr_index`, `selected_csr_index`, and (for CSR fits) `csr_index_reason`. A faster kernel can complete more steps within the same budget. Reproducing the legacy layout does not guarantee identical timed snapshots. See [validation](../release_validation/v043/README.md).

## Dense CUDA block planning

[Example](../examples/05_cuda_dense.py) · [Validation](../release_validation/v042/README.md) · [日本語](../DENSE_GPU_JA.md)

The default `gpu_block_rows="auto"` minimizes the estimated block count for a dense CUDA fit. Set a positive integer to cap the rows in a block. With enough working memory, auto processes the entire input at once. The planner prefers cached input if it gives the same block count as streaming. It reserves space for centers, norms, workspace and per-row score or ranking buffers. The additional working budget is bounded by 70% of free device memory, the optional `max_gpu_memory_mb` limit in MiB, and remaining default-pool capacity. This estimate excludes external allocations.

On a device allocation failure the engine can release cached input, retry the same offset with streamed data, then halve the streamed block size. If even the minimum allocation fails, it raises `ResourceLimitError`. Explicit GPU execution does not silently fall back to CPU.

The execution report exposes `gpu_block_plan` before retries. Check `gpu_profile` for the final `block_rows`, `input_strategy`, `blocks_per_call`, `completed_blocks`, `calls`, `gemms`, `estimated_vram_bytes`, `vram_budget_bytes` and `oom_retries`. The memory fields are estimates, not peak allocation measurements.

## Automatic configuration introduced in v0.4.1

The original defaults above still apply. See [resource-aware configuration](AUTO_CONFIGURATION.md)
for opt-in automatic backend selection, three time policies, resource estimates,
and the execution report. The existing benchmark protocol continues to target
v0.4.0 and is not silently reinterpreted as a benchmark of automatic mode.
