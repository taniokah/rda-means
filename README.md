# RDA-means

[English (EN)](README.md) · [日本語 (JA)](README_JA.md) · [简体中文 (CN)](README_CN.md) · [Other languages / 翻訳 / 翻译](#other-languages)

<p align="center">
  <img src="assets/cat-icon.png" width="128" alt="RDA-means cat icon">
</p>

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg) ![Version: 0.4.2](https://img.shields.io/badge/version-0.4.2-blue.svg) [![PyPI](https://img.shields.io/pypi/v/rda-means)](https://pypi.org/project/rda-means/) [![Zenodo concept DOI](https://zenodo.org/badge/github/1490912004.svg)](https://doi.org/10.5281/zenodo.25108292)

Relocation with Delta Updates and Annealing: time-budgeted k-means-type clustering with exact objective deltas, sequential relocation and annealing. A single Python API supports dense arrays and sparse CSR matrices. Experimental indexed CPU and hybrid CUDA execution accelerate index construction and candidate screening, while relocation remains sequential.

**v0.4.2 adds memory-aware blocking for dense GPU execution.** Given a dense matrix `X`, request CUDA explicitly. The planner chooses the fewest blocks estimated to fit. Set `gpu_block_rows=4096` to cap the block size. CPU remains the default. GPU execution requires compatible CUDA and CuPy.

```python
from rda_means import RDAMeans

model = RDAMeans(32, backend="dense", device="cuda", gpu_mode="dense_rank",
                 gpu_block_rows="auto", time_budget_ms=5000).fit(X)
print(model.gpu_profile_["block_rows"], model.gpu_profile_["gemms"])
```

[Release notes](RELEASE_NOTES_v0.4.2.md) · [GPU validation](release_validation/v042/README.md)

**Resource-aware configuration (introduced in v0.4.1)** The existing learning engines and manual defaults are unchanged. Enable automatic mode explicitly to choose Dense/CSR, CPU thread count and time budget within estimated resource ceilings. `balanced` is the default policy in automatic mode; `fast` and `quality` are also available. [API](docs/API.md) · [Automatic configuration](docs/AUTO_CONFIGURATION.md) · [Validation](release_validation/v041/README.md).

```python
from sklearn.datasets import load_digits
from rda_means import RDAMeans

X = load_digits().data / 16.0
model = RDAMeans(n_clusters=16, backend="auto", device="auto",
                 time_budget_ms="auto", policy="balanced")
model.fit(X)
print(model.selected_backend_, model.selected_threads_)
print(model.selection_reason_)
print(model.get_execution_report())
```

| Policy | Minimum nominal auto budget | Safety factor | Target relative training-MSE gap |
|---|---:|---:|---:|
| `fast` | 500 ms | 1× | 5% |
| `balanced` | 2 s | 1.5× | 1% |
| `quality` | 6 s | 3× | 0.1% |

Pilot 08 confirm: 54/54 conditions per policy met the target against a 60-second-budget reference for the selected execution configuration (162/162, Intel Xeon with two available threads, Tesla T4). These results are not accuracy guarantees. Auto selects CPU in this version; CSR indexed CPU and hybrid CUDA remain manually selectable. Time budgets are not hard wall-clock limits and memory ceilings are estimates. Explicit numeric budgets override the time policy. The auto cap (default 60 s) may override the nominal floors.

The Quickstarts use **v0.4.2** for the basic tutorial and dense GPU example. You can explore block sizes on a CPU. The optional historical CPU and GPU comparisons and the unified benchmark use v0.4.0 for reproducibility.

## Quickstart: handwritten digits

| Language / 言語 / 语言 | Google Colab |
|---|---|
| English (EN) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart.ipynb) |
| 日本語 (JA) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart_JA.ipynb) |
| 简体中文 (CN) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart_CN.ipynb) |
| Other languages / 自動翻訳 / 自动翻译 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart_Translate.ipynb) |

Learn clustering with handwritten digits: visualize cluster centers, change the number of clusters, evaluate results and compare RDA-means with Lloyd, Elkan, MiniBatchKMeans and optional official e-means. Optional CPU and GPU sections compare additional methods on dense and sparse data using the existing v0.4.0 benchmark. The basic section needs only a CPU and PyPI; no ZIP or Google Drive is required. Additional comparisons are off by default.

<a id="other-languages"></a>
### Other languages

Use your browser's page translation (e.g. [Chrome translation](https://support.google.com/chrome/answer/173424)) to read this README in another language. For Colab, use the **Other languages** notebook above to create a translated copy of the English Quickstart. Select a target language and explicitly enable translation. It sends only public explanatory Markdown to an external Google Translate service through the third-party `deep-translator` library; no code, datasets or results are sent to translation. It requires Internet access, may be unavailable, and may leave untranslated passages. Review machine-translated explanations before use. Code, parameter names, CSV columns and technical output are shared across all languages. The English, Japanese and Simplified Chinese editions work without translation services.

## Install locally

With Python 3.10 or later, install the same v0.4.2 release used by the Quickstarts from PyPI.

```bash
python -m pip install rda-means==0.4.2
```

To run the repository examples or develop the software, clone the source repository:

```bash
git clone https://github.com/taniokah/rda-means.git
cd rda-means
python -m pip install .
python examples/01_dense.py
```

For development/plotting: `python -m pip install -e '.[test,benchmark]'`. GPU execution additionally requires a compatible CUDA runtime and CuPy; the full benchmark requires separate baseline environments. Do not install competing Faiss distributions into the same Python environment.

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

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Unified_Benchmark_Colab_v040.ipynb)

1. Open the notebook using the Open in Colab button above.
2. Select a T4, L4 or A100 GPU runtime, or CPU for CPU-only testing. Leave the first settings cell unchanged. Default `MODE=demo`, `DEVICE=auto`, `THREADS=auto`.
3. Run cells in order. The notebook clones the public GitHub repository automatically; no ZIP upload is required. `REPO_REF="auto"` prefers the `v0.4.0` tag and uses `main` before that tag exists. Set `REPO_URL=""` for manual ZIP upload. The exact source version is checked. Authorize Drive for persistent storage (default on), or set `USE_DRIVE=False` for local runtime storage.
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

See [benchmark protocol](docs/BENCHMARK.md) for commands, exact timing, adaptive search, cap limits and unsupported conditions. [Release validation](release_validation/) records tests performed for this RC. Full 30-case fixed-five RC validation, adaptive-vs-legacy MSE equivalence, GPU watchdog restart remain unverified. The v0.4.0 GitHub CPU CI and ZIP-based Colab T4 demo passed; GitHub-based source retrieval was also verified in Colab at commit `b0ab8409e47512b5b17e5d22ec99b9a159737531`. No universal accuracy or speed superiority is claimed.

### Representative benchmark figures

Gaussian and synthetic CSR, k-means++ initialization, historical v0.3.3 A100 run. Coverage and protocol limitations are documented alongside the results.

| Dense Gaussian | Synthetic CSR |
| --- | --- |
| ![Gaussian benchmark](results/a100_fixed5_v033/plots/kmeanspp/03_gauss_n5000_d96_k64_mse.png) | ![CSR benchmark](results/a100_fixed5_v033/plots/kmeanspp/05_csr_n4000_d512_k16_p01_mse.png) |

## License and citation

Original software and associated documentation: [MIT License](LICENSE). External dependencies and datasets retain their own terms; see [NOTICE](NOTICE.md) and [dependency inventory](docs/THIRD_PARTY_REVIEW.md). Cite the exact software version using [CITATION.cff](CITATION.cff). The v0.4.0 release is archived on Zenodo: [version DOI](https://doi.org/10.5281/zenodo.25108293); [concept DOI (all versions)](https://doi.org/10.5281/zenodo.25108292).

**Current release (v0.4.2).** Cite [CITATION.cff](CITATION.cff) and the [versioned GitHub release](https://github.com/taniokah/rda-means/releases/tag/v0.4.2). The Zenodo version-specific DOI for v0.4.2 is not yet verified here. The concept DOI covers all versions and must not be treated as the v0.4.2-specific DOI.

> Hiroki Tanioka. RDA-means: Relocation with Delta Updates and Annealing. Version 0.4.2. Research software, 2026. <https://github.com/taniokah/rda-means/releases/tag/v0.4.2>.

**Historical release (v0.4.0).**

> Hiroki Tanioka. RDA-means: Relocation with Delta Updates and Annealing. Version 0.4.0. Research software, 2026. Zenodo. <https://doi.org/10.5281/zenodo.25108293>.
