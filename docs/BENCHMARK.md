# Benchmark protocol (frozen v0.3.3)

For Smartigan, k-sums, SA and the current release see [the paper experiments](../benchmarks/paper/README.md). This page documents the separate frozen runner.

## Unified benchmark (Linux/Colab)

Use `notebooks/RDA_means_Unified_Benchmark_Colab_v040.ipynb` or the CLI below. Run commands from the repository root, in a dedicated environment. GPU setup requires a CUDA-compatible torch/CuPy/cuML runtime (T4 and L4 are smoke-tested in prior versions; G4 is the research reference); the setup script preserves it and installs isolated official Faiss/e-means and Flash-KMeans. R and IBM use Rscript and a separate Python 3.10 environment. Do not install competing Faiss wheels into the same environment.

```bash
# Full GPU + CPU + external baseline setup:
python benchmarks/setup_environment.py --gpu --external
# CPU-only alternative: python benchmarks/setup_environment.py --external
# Download public datasets once. --scale additionally downloads RCV1.
python benchmarks/prepare.py --download "$HOME/scikit_learn_data" --scale
# Smoke (one seed, 3 deadlines, short cap grid), then fixed-five full comparison:
python benchmarks/run_benchmark.py --mode smoke --device all --external --auto-run-id --out runs
python benchmarks/run_benchmark.py --mode demo --device all --external --auto-run-id --out runs
python benchmarks/run_benchmark.py --mode confirm --device all --external --auto-run-id --out runs
# Scale uses the SAME seeds as confirm, not the historical Scale seeds.
python benchmarks/run_benchmark.py --mode scale --device all --auto-run-id --out runs
```

For CPU-only use `--device cpu`, and omit `--external` if R/IBM are not installed. Small runtimes may need fewer threads and lower memory admission settings after checking RSS. Use `--methods` / `--datasets` to select a subset. With `--auto-run-id`, the full contract determines a separate output directory. Defaults isolate CPU and GPU phases and run one worker at a time; `--parallel-workers` optionally schedules disjoint physical core masks with RAM admission. Shared bandwidth contention may affect latency. Full experiment may be lengthy, especially e-means; smoke timings are not publication results. To resume use **exactly the same command and environment**; the run contract and SHA-256 job ledger reject changed conditions. No historical results are imported. The old CPU-only `python -m rda_means.benchmark` remains as a development tool, not the unified runner.

### Comparison matrix

| Method | Dense | CSR | Execution |
|---|---|---|---|
| RDA-CPU | native | native | 1/2/4/8 threads; native kernel |
| RDA-CPU-Parallel | unsupported | native | experimental v160.3 indexed CPU patch |
| RDA-GPU-Index / Both | unsupported | native | hybrid CUDA |
| Lloyd / Elkan / MiniBatchKMeans | native | native | CPU |
| SparseKmeans-Lloyd / Elkan | unsupported | native | CPU |
| Faiss-CPU / e-means-CPU | native | bounded densification | CPU |
| Faiss-GPU / Faiss-GPU-Reuse / e-means-GPU / Flash-KMeans / cuML | native | bounded densification | GPU |
| Hartigan-controlled / converged / fullK | native | first two only | CPU 1 thread |
| R Hartigan–Wong / IBM Hartigan | both dense | IBM only | Series B, CPU 1 thread |

### Protocol and outputs

Series A: 21 confirm datasets, 9 scale datasets, fixed seeds 961501–961505, random and greedy k-means++, 5/50/500/1000/2000/10000/60000 ms. Common data hashes and expected initial-centroid hashes are audited; one-thread PCA/SVD arrays are cached outside timing. Native CSR versus converted dense is labelled; conversion of CSR to float32 dense is allowed only below 512 MiB. Independent official capped fits use the adaptive timing-only cap search by default in Confirm/Scale; select `--cap-search legacy` to reproduce the prior search policy (Smoke/Demo retain limited caps); RDA uses anytime snapshots. Train MSE selects the best eligible measured fit, never validation/test. Warmup/JIT checks, GPU synchronization and cap audit are inherited from Fix4. Initialization-only records are excluded from the fit-only output; inspect stage and availability. Finite cap exploration cannot prove globally optimal coverage; unresolved cap coverage is retained in per-job audit logs. Unsupported, timeout, and worker errors are not equivalent. Full runs require all workers and common input checks to pass.

Series B: R and IBM require effective means from the same repaired initial partition. The existing v160 Fix2 code uses one 100-iteration cap, and timing excludes external process/file transport (reported separately). It is a separate comparison track with its own matched RDA; do not merge its results into the Series A performance ranking. Same fixed five seeds in new runs. This legacy external cap protocol is not yet a dynamically expanded, end-to-end time-envelope comparison; the Series B code also uses its historical CSV/JSON resume mechanism rather than the Series A commit ledger. Scale Series B is not integrated.

Outputs: `raw_checkpoint_results.csv`, `best_fit_only.csv`, `fit_only_availability.csv`, `paired_fit_only.csv`, `hash_audit.csv`, `SERIES_A_AUDIT_PASS.json`, `BENCHMARK_COMPLETE.json`, per-job CSV/commit/cap/profile/environment logs and separate `series_b/`. Dataset caches and intermediate arrays are not distributed. `BENCHMARK_COMPLETE.json` means requested jobs completed, not every method supported every dataset or every cap search fully bracketed.

## Demo mode (v0.3.2)

`demo` uses Digits and the small synthetic CSR dataset, seed 961501, both initializations, and deadlines 5/50/500/1000/2000 ms. External Series A fits explore a finite grid 1/2/5/10/20/50/100/200 (plus 0.25/0.5 epochs for e-means), without refinement. RDA retains its original anytime snapshots; the external Hartigan Series B uses its separate fixed-100 protocol capped at 2000 ms. It is a descriptive example, not a full search or a ranking of optimized methods. Wall time includes setup, warmup and repeated fits and is not capped by the per-fit deadline. `smoke`, `confirm`, and `scale` retain their previous conditions. With Drive enabled, ZIPs are stored under `MyDrive/RDA-means-benchmark/exports`; browser auto-download is off by default. Prior runs stay separate; use the previous version to resume a v0.3.1 run.

## Adaptive cap search (v0.3.3)

Confirm/Scale use `--cap-search adaptive` by default. `legacy` retains the exact v0.3.2 search function, not the old run identity. `--seed-count 1` through `5` selects a prefix of the same five fixed seeds; subsets are labelled Pilot, never full Confirm. Smoke/Demo budgets, data and grids remain unchanged.

```bash
# Recommended A100 pilot, before full Confirm. Seven unchanged time budgets.
python benchmarks/run_benchmark.py --mode confirm --device gpu --methods e-means-GPU --datasets digits_k16 gauss_n5000_d96_k64 --seed-count 1 --cap-search adaptive --auto-run-id --out runs
```

The adaptive scheduler calibrates with small caps, predicts a 95% budget target from measured cap/latency, accepts a measured fit at >=90% of a deadline, and uses up to three additional probes per budget. Growth is limited to 20x and the existing cap ceiling. Only timing and official early-stop evidence enter scheduling. Nonlinear, nonmonotone and epoch-dependent schedules can be underexplored. Selection is still train-only among measured, eligible independent fits; no latency prediction or censored run is used as a performance measurement. A 180-second watchdog covers a **whole instrumented official-fit trial** (including recipe warmup, retries, synchronization and scoring). It kills the worker process and records censoring, not a measured latency; up to 32 worker restarts are permitted. It is not a strict 60-second fit deadline and does not cover setup, data preparation, initial warmups, RDA/Hartigan anytime paths or external Series B. Trial checkpoint JSONs are checksummed and scoped to the exact run contract, method, input hashes, seed, init and cap; only successful measurements or explicit censoring are replayed. Commit/audit still operates at dataset/seed pair level. Resume needs the same contract/hardware/software. The worker ETA is an extrapolation of completed pairs and may be inaccurate when datasets vary.

Historical v0.3.3 A100 pilot and four-case fixed-five results are described in the release README and results directory. They do not establish adaptive/legacy MSE equivalence. No change to training or comparison policy in RC1.
