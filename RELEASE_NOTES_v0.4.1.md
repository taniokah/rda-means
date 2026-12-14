# RDA-means v0.4.1 — Resource-aware automatic configuration

RDA-means now offers opt-in automatic execution configuration while retaining
its exact-delta relocation, annealing and existing manual defaults.

## Highlights
- Resource-aware Dense/CSR selection and CPU thread limits; estimated RAM limits.
- Automatic time budgets with `fast`, `balanced` (default policy) and `quality`.
- Execution reports with selected configuration, reasons, timing, warnings and observed termination status.
- Existing indexed CPU and hybrid CUDA modes remain available through manual selection.
- English, Japanese and Simplified Chinese Quickstarts; historical comparisons remain pinned to v0.4.0.

```python
from sklearn.datasets import load_digits
from rda_means import RDAMeans
X = load_digits().data / 16.0
m = RDAMeans(n_clusters=16, backend="auto", device="auto",
             time_budget_ms="auto", policy="balanced")
m.fit(X)
print(m.get_execution_report())
```

## Validation and limitations
Pilot 08 confirm: 410 executions, zero unexpected errors, and 54/54 conditions
per policy meeting the respective training-MSE relative-gap targets against its
selected configuration's 60-second-budget reference (162/162). Two manual CUDA
modes were tested on Tesla T4. This is empirical evidence, not a guarantee of
precision, convergence, global optimality, strict wall-clock time or process
memory limits. Auto selects CPU in this release; no claim of automatic GPU
speedup is made. The existing benchmark protocol is not changed.

See [automatic configuration](docs/AUTO_CONFIGURATION.md) and
[validation evidence](release_validation/v041/README.md). MIT license.
