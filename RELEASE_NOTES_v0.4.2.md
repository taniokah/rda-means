# RDA-means v0.4.2

Dense GPU execution can now select a block size from available device memory. CPU remains the default. Use a compatible CUDA runtime and CuPy for GPU execution.

```python
from rda_means import RDAMeans

model = RDAMeans(32, device="cuda", backend="dense", gpu_mode="dense_rank",
                 gpu_block_rows="auto", time_budget_ms=5000).fit(X)
print(model.gpu_profile_)
```

- Use `dense` for GPU scoring, or `dense_rank` for scoring with selected ranking stages on the GPU. Cluster updates remain sequential on the CPU.
- Set `gpu_block_rows` to a positive integer for a row cap. The planner also considers `max_gpu_memory_mb`, free device memory and the existing pool limit. Under pressure it can stream data and retry smaller tiles.
- The execution report records planned and effective sizes, transfers and allocation retries.

On 15 Gaussian shapes at fixed work, auto was faster than the single-thread CPU on 13. When the fixed cap required multiple blocks, median shape ratios corresponded to 6.62% less time versus 4096 rows and 3.93% versus 8192 rows. Across the entire grid, reductions were 6.26% and 0.001%, respectively. All 1,800 GPU runs matched the CPU on final centers, saved-event hashes and split MSE. These measurements cover one GPU and inputs up to 16,385 rows.

[Protocol and results](https://github.com/taniokah/rda-means/blob/v0.4.2/release_validation/v042/README.md)

Tested wheel SHA-256: `9fe9e25885c55bfd34485418bcbbce6354f20707bcb77c14840e08dfd37c8ec7`.
