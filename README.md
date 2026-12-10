# RDA-means

<p align="center">
  <img src="assets/cat-icon.png" width="128" alt="Cat icon (design preview)">
</p>

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg) ![Version: 0.4.0rc1](https://img.shields.io/badge/version-0.4.0rc1-orange.svg)

Relocation with Delta Updates and Annealing: time-budgeted k-means-type clustering with exact objective deltas, sequential relocation and annealing. A single Python API supports dense arrays and sparse CSR matrices. Experimental indexed CPU and hybrid CUDA execution accelerate index construction and candidate screening, while relocation remains sequential.

**Release candidate.** The software is version `0.4.0rc1` (PEP 440); the learning kernels and comparison policies are frozen from `0.3.3.dev0`. [日本語](README_JA.md) · [API](docs/API.md) · [Benchmark protocol](docs/BENCHMARK.md) · [Release gates](docs/RELEASE_CHECKLIST.md).

## Install locally

Python >=3.10; Linux/Colab is the verified benchmark platform. Install the core package from the extracted repository (NumPy, SciPy, scikit-learn, Numba and threadpoolctl are required):

```bash
python -m pip install .
python examples/01_dense.py
```

For development/plotting: `python -m pip install -e '.[test,benchmark]'`. No PyPI upload has been made. GPU execution additionally requires a compatible CUDA runtime and CuPy; the full benchmark requires separate baseline environments. Do not install competing Faiss distributions into the same Python environment.

```python
from sklearn.datasets import load_digits
from rda_means import RDAMeans

X = load_digits().data / 16.0
model = RDAMeans(n_clusters=16, random_state=961501, time_budget_ms=1000)
model.fit(X)
print(model.labels_, model.cluster_centers_.shape, model.mse_, model.time_ms_)
```

`mse_` is SSE/n, not SSE/(n*d). `time_budget_ms` is a snapshot deadline, not a hard wall-clock timeout; default warmup, input validation and post-fit scoring are separate. See [API](docs/API.md) for unsupported formats, canonical CSR, thread behavior and GPU requirements. Executable examples: [dense](examples/01_dense.py), [sparse](examples/02_csr.py), [indexed CPU](examples/03_indexed_cpu.py), [CUDA hybrid](examples/04_cuda_csr.py).

## Colab: run the demo

1. Open `notebooks/RDA_means_Unified_Benchmark_Colab_v040rc1.ipynb` in Google Colab.
2. Select a T4, L4 or A100 GPU runtime, or CPU for CPU-only testing. Leave the first settings cell unchanged. Default `MODE=demo`, `DEVICE=auto`, `THREADS=auto`.
3. Run cells in order, upload `RDA-means-v0.4.0-rc1.zip` when prompted, and authorize Drive if you want persistent storage (default on). Set `USE_DRIVE=False` for local runtime storage instead. `REPO_URL` can be used with a hosted repository containing this exact version. The notebook checks the exact source version.
4. Results, graphs and logs are written to `MyDrive/RDA-means-benchmark/exports/`. Automatic browser download is off. A new version produces a separate run contract. Use the original source version and environment to resume older runs.

| Mode | Cases | Seeds | Time budgets |
|---|---:|---:|---|
| quickstart | direct API | 1 | API check |
| smoke | 2 | 1 | 5/50/500 ms |
| demo (default) | 2 | 1 | 5/50/500/1000/2000 ms |
| confirm | 21 | 5 | 5–60000 ms (7 budgets) |
| scale | 9 | 5 | same 7 budgets |
| dataset_check | 30 | 1 | no fitting |

Demo is a limited-cap-grid illustration, not an optimized-method ranking. Confirm/Scale can take many hours. The total runtime is not the fit deadline. Full benchmark setup may download external packages or datasets, and needs appropriate Linux resources and network access. CPU parallel experiments can exhibit shared-resource contention; use isolated workers for latency comparisons.

## Verified results from v0.3.3

The supplied A100-SXM4-40GB benchmark export covers four representative datasets, five fixed seeds (961501–961505), random and k-means++ initialization, 37 configurations, and seven time budgets. It is a **Confirm subset**, not the full 21-case Confirm run. 740/740 Series A jobs completed, 59,388 raw rows and 6,995 selected fits; all 40 input groups passed. Both initializations have complete plots for all four datasets in [results/a100_fixed5_v033](results/a100_fixed5_v033/README.md). These are v0.3.3 measurements, not new RC1 hardware measurements. The original contract's 83 source hashes match the baseline archive; only version metadata, run-name prefix and visualization default differ in RC1's Python/R source. Series B is separate. No cross-dataset averaging is used in the release plots.

See [benchmark protocol](docs/BENCHMARK.md) for commands, exact timing, adaptive search, cap limits and unsupported conditions. [Release validation](release_validation/) records tests performed for this RC. Full 30-case fixed-five RC validation, adaptive-vs-legacy MSE equivalence, GPU watchdog restart and live GitHub CI remain unverified. No universal accuracy or speed superiority is claimed.

### Representative benchmark figures

Gaussian and synthetic CSR, k-means++ initialization, historical v0.3.3 A100 run. Coverage and protocol limitations are documented alongside the results.

| Dense Gaussian | Synthetic CSR |
| --- | --- |
| ![Gaussian benchmark](results/a100_fixed5_v033/plots/kmeanspp/03_gauss_n5000_d96_k64_mse.png) | ![CSR benchmark](results/a100_fixed5_v033/plots/kmeanspp/05_csr_n4000_d512_k16_p01_mse.png) |

## License and citation

Original software and associated documentation: [MIT License](LICENSE). External dependencies and datasets retain their own terms; see [NOTICE](NOTICE.md) and [dependency inventory](docs/THIRD_PARTY_REVIEW.md). Cite the exact software version using [CITATION.cff](CITATION.cff). No DOI is assigned in this package.

> Hiroki Tanioka. RDA-means: Relocation with Delta Updates and Annealing. Version 0.4.0rc1. Research software, 2026.
