# Changelog

## 0.4.3 — CSR index selection and CPU comparison suite

- Add the [comparison runner and archived protocols](benchmarks/paper/README.md), Smartigan, k-sums I_m and I_s, SA controls, paired summaries and a CPU notebook.
- Pass the selected CSR index through the development benchmark and record the actual layout.

- Select packed or linked postings after CSR backend selection. Expose the choice and reason.
- Add CPU parity tests for relocation, reheat, rollback and quenching. See [validation](release_validation/v043/README.md).

## 0.4.2 — dense GPU scoring and memory-aware block sizing

- Add explicit CUDA modes `dense` for scoring and `dense_rank` for scoring and selected ranking stages. CPU retains sequential relocation and annealing decisions.
- Set `gpu_block_rows="auto"` by default for dense GPU runs. A positive integer caps rows per block. The planner considers resident and streamed input and respects the working-memory budget.
- Record the initial plan and the effective block size, transfers, matrix products and allocation retries. Preserve the CPU default and existing CSR modes.
- Add a [paired fixed-work evaluation](release_validation/v042/README.md) and CPU and CUDA regression tests.


## 0.4.1 — resource-aware automatic configuration
- Promote the validated 0.4.1rc1 to 0.4.1; change version metadata only in Python package code.
- Three opt-in policies with automatic time budgets, conservative resource estimates and execution reports. Existing defaults remain unchanged.
- Pilot 08 confirm (Intel Xeon, 2 available threads, Tesla T4): all 54 conditions per policy met the respective training-MSE target relative to its selected configuration's 60-second-budget reference (162/162); two manual CUDA modes passed. These are empirical results, not guarantees.
- Update English, Japanese and Simplified Chinese Quickstarts; retain the historical v0.4.0 optional benchmark protocol.
- See [automatic configuration](docs/AUTO_CONFIGURATION.md) and [validation](release_validation/v041/README.md) for limitations. Hosted CI, production publishing and DOI assignment are separate release steps.

## 0.4.1rc1 — resource-aware configuration (candidate)
- Opt-in automatic Dense/CSR selection with explicit resource ceilings and short-time guard.
- `fast`, `balanced`, `quality` automatic time policies, exploratory Pilot 02 calibration and configurable cap.
- Execution reports, selected configuration, timing observations, objective checkpoints and honest termination status.
- Preserve v0.4.0 defaults and all learning kernels. GPU and indexed CPU remain manually selectable.
- Independent policy/GPU/heterogeneous-hardware validation remains a release gate.

## 0.4.0 — stable release preparation
- Promote the RC1 package version to 0.4.0; synchronize CI, citation, documentation, and Colab source version.
- Use a separate run-name prefix for the stable benchmark; retain historical RC1 evidence.
- No learning-kernel or benchmark search-policy changes. Stable hosted CI and live Colab checks remain release gates.

## 0.4.0rc1 — release candidate
- Freeze v0.3.3 core (all 21 non-version package Python files identical) and benchmark learning/search policies.
- Default Colab Demo, version check, distinct run name/environment, full-dataset visualization by default.
- Local installation documentation and executable dense/CSR/indexed/CUDA examples.
- Curated v0.3.3 A100 four-case fixed-five result tables and plots; both initializations, Series B separate.
- Root MIT license and software citation, bilingual README, dependency inventory and CI wheel test workflow.
- Documentation and packaging metadata update only; package/benchmark source, notebook and historical results unchanged.

## 0.3.3.dev0
- Timing-only adaptive cap search, per-trial checkpoint and watchdog; retain legacy policy.
## 0.3.2.dev0
- Limited-grid Demo, Drive export, default browser download off.
## 0.3.1.dev0
- Colab settings, automatic hardware selection, dataset checks and audited visualization.
## 0.3.0.dev0
- T4-compatible official e-means backend and contract-based run IDs.
## 0.2.0.dev0 / 0.1.0.dev0
- Unified benchmark and initial package API.
