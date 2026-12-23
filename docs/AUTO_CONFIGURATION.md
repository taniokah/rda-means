# Resource-aware configuration (0.4.3)

After backend selection, the CSR index rule can choose contiguous postings on CPU. It does not select a dense backend or change the budget regression. See [CPU CSR index](API.md#cpu-csr-index).

The CPU selection policies introduced in 0.4.1 remain in effect. Explicit dense GPU execution now includes per-fit [block planning](API.md#dense-cuda-block-planning). The historical benchmark continues to target 0.4.0.

```python
from rda_means import RDAMeans
m = RDAMeans(n_clusters=64, backend="auto", device="auto",
             max_threads="auto", max_memory_mb="auto",
             max_gpu_memory_mb="auto", time_budget_ms="auto",
             policy="balanced", max_time_budget_ms=60000)
m.fit(X)
print(m.selected_backend_, m.selected_device_, m.selected_threads_)
print(m.selected_time_budget_ms_, m.selection_reason_)
print(m.get_execution_report())
```

## Configuration contract

| Setting | Behavior |
|---|---|
| `backend` | `native` (legacy default), `auto`, `dense`, `csr`; automatic/forced conversion is explicit opt-in. |
| `device` | `cpu` (legacy default), `cuda` (`gpu` alias in new adapter), `auto`. Auto uses CPU only in this version: Pilot 07 selected no GPU/CSR-parallel modes. The GPU is not probed in auto. For CUDA, choose a compatible dense or CSR mode. |
| `max_threads` | Positive integer upper bound or `auto`. In automatic selection, omitted/auto means floor(75% of detected CPU capacity), at least 1. Explicit cap is clipped to detected capacity. Native/forced manual mode preserves `n_threads` unless `max_threads='auto'`. |
| `max_memory_mb` | Positive number in MiB or `auto`. Automatic/limited path uses at most 70% of detected free RAM, further capped by the user limit; if detection fails, conservative 512 MiB estimate. |
| `max_gpu_memory_mb` | Positive number in MiB or `auto`; explicit CUDA uses at most 70% of detected free VRAM and the smaller user/pool cap. The CuPy default memory pool cap is temporarily set and restored. Other GPU allocations are not controlled. |
| `time_budget_ms` | Numeric (legacy default 1000) or `auto`. Numeric overrides policy. In new adapter, pre-engine overhead is deducted from the snapshot deadline. Warmup, JIT, post-fit scoring and reporting may exceed the deadline. |
| `policy` | `fast`, `balanced` (default), `quality`. Affects automatic time budgets only. Does not alter annealing, reheating or stopping conditions. |
| `max_time_budget_ms` | Positive auto-time cap (default 60,000 ms); explicit numeric budgets are not silently capped. |

For dense GPU execution use `RDAMeans(backend="dense", device="cuda", gpu_mode="dense_rank", gpu_block_rows="auto")`. For CSR use `RDAMeans(..., backend='csr', device='cuda',
gpu_mode='index' or 'both', n_threads=1)`; the existing `parallel_mode='indexed'`
CPU CSR mode remains available. GPU use is not required for auto. No new
runtime dependencies are introduced. Linux cgroup v2/affinity detection is used
where available; other platforms have conservative fallbacks. Resource limits
are estimates, not process isolation or hard memory guarantees. Concurrent
external changes to RAM, CPU limits, CUDA context and pools are not controlled.

## Selection and budgets

* Fixed Rule: prefer input representation at <=50 ms; otherwise CSR for
  nonzero density <=10%, Dense above 10%. Prefer 4 CPU threads for Dense,
  1 for CSR, constrained to feasible choices. Memory estimate is intentionally
  more conservative than Pilot 07 (64-bit CSR storage allowance). A 5 ms
  guard skips the dense nonzero scan and prevents implicit format conversion;
  explicit forced formats are still honored if feasible. Validation itself
  may scan the input. If no candidate is feasible, raise `ResourceLimitError`.
* Automatic time calibration: Pilot 02, 1,424 strict matched trained paths
  (714 Dense and 710 CSR; maximum observed budgets 10 or 60 seconds).
  Regress log earliest checkpoint budget reaching training MSE within 5%, 1%,
  0.1% of the same path's final trained MSE; six small ridge fits with nonnegative
  slopes and a 90th-percentile in-sample residual margin. This is an exploratory
  calibration, not independent coverage and not a global optimum.
* `fast`: 1x safety factor, minimum nominal 500 ms; `balanced`: 1.5x, 2 s;
  `quality`: 3x, 6 s. Enforce nondecreasing budgets across policies and apply the
  user cap. No thread-speed discount is assumed. The cap can override floors;
  report explicitly warns when capped. Auto retains quarter/half/final
  snapshots for diagnostics, not new early stopping or repeated restarts.
* A short or capped run can still return only an initial snapshot; the report
  identifies it. It may also raise `BudgetExceededError` if no snapshot fits.
  No claim of 5%/1%/0.1% accuracy on an unseen dataset is made.

## Report

`get_execution_report()` returns a detached dictionary after success or failure.
`selected_backend_`, `selected_device_`, `selected_threads_`,
`selected_time_budget_ms_`, `selection_reason_`, `termination_reason_`,
`converged_`, `budget_exhausted_`, `elapsed_time_ms_`, `optimization_time_ms_`,
`selection_time_ms_`, `conversion_time_ms_`, `best_objective_`,
`objective_history_` are available. Report includes candidate estimates, rejected
modes, detected/allowed resources, safety factor, stage, requested and effective
budgets and warnings for the new adapter. Legacy report only records the known
manual configuration and final objective. `time_ms_` remains the selected
engine snapshot time. `optimization_time_ms_` observes the engine invocation
(includes initialization and patch synchronization; excludes warmup and final
scoring), not a hard wall-time deadline. `budget_exhausted_` records observed
engine time reaching its deadline or a no-snapshot failure; actual internal
stop cause is not exported. `converged_` is `None`, not a false assertion of
convergence. `best_objective_` is the minimum observed nearest-centroid SSE
among retained scored snapshots; `inertia_` is the returned model's SSE.
`objective_history_` records only scored retained snapshots, not every move.
`predict` accepts either supported representation and uses selected threads.
`checkpoints` requires numeric time when auto time is enabled; checkpoint keys
remain caller deadlines and snapshot times remain engine-relative. The outer
arrival time is separately reported. Fit failure invalidates prior fitted state.

## Validation and limits

Pilot 08 confirm validated 410 executions (including expected budget failures),
with zero unexpected errors. On the tested Intel Xeon/Tesla T4 environment
(two available CPU threads), all 54 conditions per policy met their training-MSE
target versus a 60-second-budget reference using the selected configuration.
Manual CUDA Index and Both executed successfully. See the [validation record](../release_validation/v041/README.md).
The reference is not a global optimum; targets are empirical, not guarantees.
Strict wall time, process RSS limits and generalization to other hardware are
not guaranteed. Hosted CI and publication are separate steps. The archived
0.4.0 DOI is specific to 0.4.0; cite the exact version via CITATION.cff.
