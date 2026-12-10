# Changelog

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
