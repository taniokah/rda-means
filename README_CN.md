# RDA-means — 简体中文

[English (EN)](README.md) · [日本語 (JA)](README_JA.md) · [简体中文 (CN)](README_CN.md) · [Other languages / 翻訳 / 翻译](#other-languages)

<p align="center">
  <img src="assets/cat-icon.png" width="128" alt="RDA-means cat icon">
</p>

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg) ![Version: 0.4.2](https://img.shields.io/badge/version-0.4.2-blue.svg) [![PyPI](https://img.shields.io/pypi/v/rda-means)](https://pypi.org/project/rda-means/) [![Zenodo concept DOI](https://zenodo.org/badge/github/1490912004.svg)](https://doi.org/10.5281/zenodo.25108292)

Relocation with Delta Updates and Annealing（逐点迁移、增量更新与模拟退火）：在给定时间预算下，利用精确的目标函数变化量、逐点迁移和退火进行 k-means 类聚类。统一的 Python API 支持稠密数组和 CSR 稀疏矩阵。实验性的倒排索引 CPU 并行及 CUDA 混合实现加速索引构建与候选筛选，迁移仍按顺序执行。

**v0.4.2 支持根据显存自动选择稠密矩阵的分块行数。** 对稠密矩阵 `X` 显式启用 CUDA 后，程序在估计的显存预算内尽量减少分块数。可用 `gpu_block_rows=4096` 设置上限。默认使用 CPU。GPU 运行需要兼容的 CUDA 环境和 CuPy。

```python
from rda_means import RDAMeans

model = RDAMeans(32, backend="dense", device="cuda", gpu_mode="dense_rank",
                 gpu_block_rows="auto", time_budget_ms=5000).fit(X)
print(model.gpu_profile_["block_rows"], model.gpu_profile_["gemms"])
```

[更新说明](RELEASE_NOTES_v0.4.2_CN.md) · [GPU 验证](release_validation/v042/README.md)

**基于资源限制的自动配置（自 v0.4.1 引入）** 保留原有学习核心与手动默认设置。显式启用自动配置后，可在估计的资源上限内选择 Dense/CSR、CPU 线程数和时间预算。自动配置的默认策略为 `balanced`。[API](docs/API.md) · [自动配置说明](docs/AUTO_CONFIGURATION.md) · [验证结果](release_validation/v041/README.md)。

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

| 策略 | 自动时间预算的名义下限 | 安全系数 | 相对参考训练 MSE 的目标误差 |
|---|---:|---:|---:|
| `fast` | 500 ms | 1 倍 | 5% |
| `balanced` | 2 秒 | 1.5 倍 | 1% |
| `quality` | 6 秒 | 3 倍 | 0.1% |

Pilot 08 最终验证中，每种策略均有 54/54 个条件达到相应目标（共 162/162；Intel Xeon、2 个可用线程、Tesla T4）。参考结果来自所选配置的 60 秒预算，并不保证未知数据的精度。本版本自动选择 CPU；CSR 并行 CPU 和 CUDA 混合模式可手动指定。时间预算并非严格的实际运行时间上限，内存上限为估计值。显式数值时间预算优先于策略，自动时间上限（默认 60 秒）可覆盖名义下限。

快速入门基础篇和稠密矩阵 GPU 示例使用 **v0.4.2**。在 CPU 上也可以估计分块数。为复现以往的实验，可选的 CPU 和 GPU 比较以及统一基准测试仍使用 v0.4.0。

## 快速入门：手写数字聚类

| Language / 言語 / 语言 | Google Colab |
|---|---|
| English (EN) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart.ipynb) |
| 日本語 (JA) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart_JA.ipynb) |
| 简体中文 (CN) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart_CN.ipynb) |
| Español (ES) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart_ES.ipynb) |
| Français (FR) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart_FR.ipynb) |
| Other languages / 自動翻訳 / 自动翻译 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart_Translate.ipynb) |

以手写数字为例，学习簇中心可视化、改变簇的数量和聚类评价，并与 Lloyd、Elkan、MiniBatchKMeans 及可选的官方 e-means 比较。可选的 CPU 和 GPU 比较篇使用 v0.4.0 现有基准测试，在稠密和稀疏数据上比较其他方法。基础篇仅需 CPU 和 PyPI，无需 ZIP 或 Google Drive。附加比较默认关闭。

<a id="other-languages"></a>
### 其他语言

在 Colab 中打开 **Other languages**，选择 CPU 运行环境，填写 `fr` 或 `es` 等语言代码并运行所有单元。默认为西班牙语（`es`）。西班牙语和法语优先使用匹配的内置译文。其他语言或指定模型模式使用 [M2M100 INT8](https://huggingface.co/jncraton/m2m100_418M-ct2-int8) 和 CTranslate2 在 CPU 上翻译。首次下载模型约 496 MB。正文不发送到外部翻译服务。代码和链接保持不变。含保留英文片段的文件标记为 `PARTIAL`。使用前请核对术语。README 可用浏览器的网页翻译功能阅读。


## 本地安装

使用 Python 3.10 或更高版本，从 PyPI 安装与快速入门相同的 v0.4.2。

```bash
python -m pip install rda-means==0.4.2
```

要运行仓库示例或开发软件，请克隆源码仓库：

```bash
git clone https://github.com/taniokah/rda-means.git
cd rda-means
python -m pip install .
python examples/01_dense.py
```

开发与绘图：`python -m pip install -e '.[test,benchmark]'`。GPU 执行还需要兼容的 CUDA 运行环境及 CuPy；完整的基准测试需要单独的对比方法运行环境。不要在同一 Python 环境中安装相互冲突的 Faiss 发行包。

```python
from sklearn.datasets import load_digits
from rda_means import RDAMeans

X = load_digits().data / 16.0
model = RDAMeans(n_clusters=16, random_state=961501, time_budget_ms=1000)
model.fit(X)
print(model.labels_, model.cluster_centers_.shape, model.mse_, model.time_ms_)
```

`mse_` 是 SSE/n，而非 SSE/(n*d)。`time_budget_ms` 是结果快照的时间期限，不是整个运行过程的强制超时；默认预热、输入检查及拟合后评价另行计算。关于不支持的数据格式、规范 CSR 格式、线程行为和 GPU 要求，请参阅 [API](docs/API.md)。可运行示例：[稠密数据](examples/01_dense.py)、[稀疏数据](examples/02_csr.py)、[倒排索引 CPU](examples/03_indexed_cpu.py)、[CUDA 混合实现](examples/04_cuda_csr.py)。

## Colab：运行基准测试演示

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Unified_Benchmark_Colab_v040.ipynb)

1. 点击上面的 Open in Colab 打开 Notebook。
2. 选择 T4、L4 或 A100 GPU 运行环境，也可以只使用 CPU。保持第一个设置单元不变，默认 `MODE=demo`、`DEVICE=auto`、`THREADS=auto`。
3. 按顺序运行单元。Notebook 自动克隆公开 GitHub 仓库，不需要上传 ZIP。`REPO_REF="auto"` 优先使用 `v0.4.0` 标签，在标签存在之前使用 `main`。将 `REPO_URL=""` 可切换至手动上传 ZIP。程序会检查源码的确切版本。若使用持久存储（默认开启），请授权 Drive；也可以设定 `USE_DRIVE=False`，仅在当前运行环境中保存。
4. 结果、图表及日志写入 `MyDrive/RDA-means-benchmark/exports/`。默认不自动下载。新版本会产生独立的运行配置；若需继续以前的运行，请使用原源码版本和原环境。

| 模式 | 实验条件数 | 随机种子数 | 时间预算 |
|---|---:|---:|---|
| quickstart | API 直接调用 | 1 | API 检查 |
| smoke | 2 | 1 | 5/50/500 ms |
| demo（默认） | 2 | 1 | 5/50/500/1000/2000 ms |
| confirm | 21 | 5 | 5–60000 ms（7 个预算） |
| scale | 9 | 5 | 同样的 7 个预算 |
| dataset_check | 30 | 1 | 不进行拟合 |

Demo 是有限的迭代上限搜索演示，不是各方法最优性能的排名。Confirm/Scale 可能耗时较长；总耗时并不等于单次拟合的时间期限。完整的基准测试可能需要下载外部软件包或数据集，并需要合适的 Linux 资源和网络。CPU 并行实验可能存在共享资源竞争；比较延迟时应使用独立的工作进程。

## v0.3.3 的已验证结果

提供的 A100-SXM4-40GB 基准测试导出数据涵盖 4 个代表性数据集、5 个固定随机种子（961501–961505）、Random 和 k-means++ 两种初始化、37 种配置及 7 个时间预算。这是 **Confirm 的子集**，而不是完整的 21 个条件。主要比较实验（Series A）完成 740/740 个任务，包含 59,388 条原始记录及 6,995 条选定拟合记录；40 个公共输入组全部通过检查。两种初始化下的 4 个数据集均有完整图表，见 [results/a100_fixed5_v033](results/a100_fixed5_v033/README.md)。这些是 v0.3.3 的测量结果，并非 RC1 的新硬件测量。原实验配置中的 83 个源码哈希与基准存档一致；RC1 的 Python/R 源码仅有版本元数据、运行名称前缀和可视化默认值不同。外部 Hartigan 比较单独处理。发布图表不对不同数据集求平均。

关于命令、精确计时、自适应搜索、迭代上限和不支持的条件，请参阅 [基准测试协议](docs/BENCHMARK.md)。[发布验证](release_validation/) 记录 RC 的测试。尚未验证全部 30 个条件的固定五种子 RC 测试、自适应搜索与旧搜索的 MSE 等价性、GPU 监控超时后的重启。v0.4.0 的 GitHub CPU CI 和基于 ZIP 的 Colab T4 demo 已通过；Colab 中从 GitHub 直接获取源码也已验证（commit `b0ab8409e47512b5b17e5d22ec99b9a159737531`）。不主张普遍的精度或速度优势。

### 代表性基准测试图表

高斯数据和合成 CSR 数据，k-means++ 初始化，来自历史 v0.3.3 A100 实验。覆盖范围与协议限制记录在结果说明中。

| 稠密高斯数据 | 合成 CSR 数据 |
| --- | --- |
| ![Gaussian benchmark](results/a100_fixed5_v033/plots/kmeanspp/03_gauss_n5000_d96_k64_mse.png) | ![CSR benchmark](results/a100_fixed5_v033/plots/kmeanspp/05_csr_n4000_d512_k16_p01_mse.png) |

## 许可证和引用

原始软件及附属文档采用 [MIT License](LICENSE)。外部依赖项及数据集遵循各自的使用条款，见 [NOTICE](NOTICE.md) 和 [依赖项清单](docs/THIRD_PARTY_REVIEW.md)。

**当前版本（v0.4.2）**

引用此版本时，请使用[版本专属 DOI](https://doi.org/10.5281/zenodo.25193976)。 [GitHub 发布页](https://github.com/taniokah/rda-means/releases/tag/v0.4.2) · [CITATION.cff](CITATION.cff) · [所有版本的概念 DOI](https://doi.org/10.5281/zenodo.25108292)

> Tanioka, H. (2026). *RDA-means: Relocation with Delta Updates and Annealing* (v0.4.2) [Software]. Zenodo. <https://doi.org/10.5281/zenodo.25193976>.

**历史版本（v0.4.0）。**

> Hiroki Tanioka. RDA-means: Relocation with Delta Updates and Annealing. Version 0.4.0. Research software, 2026. Zenodo. <https://doi.org/10.5281/zenodo.25108293>.
