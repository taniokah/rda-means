# RDA-means — 日本語

[English (EN)](README.md) · [日本語 (JA)](README_JA.md) · [简体中文 (CN)](README_CN.md) · [Other languages / 翻訳 / 翻译](#other-languages)

<p align="center">
  <img src="assets/cat-icon.png" width="128" alt="RDA-means cat icon">
</p>

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg) ![Version: 0.4.2](https://img.shields.io/badge/version-0.4.2-blue.svg) [![PyPI](https://img.shields.io/pypi/v/rda-means)](https://pypi.org/project/rda-means/) [![Zenodo concept DOI](https://zenodo.org/badge/github/1490912004.svg)](https://doi.org/10.5281/zenodo.25108292)

Relocation with Delta Updates and Annealing（逐次移動・差分更新・焼きなまし）。Dense/CSR、CPU、実験的CSR並列・CUDAハイブリッドを1つのPython APIで利用できます。

**v0.4.2 は密行列のGPU処理でブロック行数を自動調整します。** 密行列 `X` に対して CUDA を明示的に指定すると、推定メモリ予算の範囲でブロック数を最小化します。`gpu_block_rows=4096` のように上限を指定できます。既定はCPUです。GPUを使うには互換性のあるCUDA環境とCuPyが必要です。

```python
from rda_means import RDAMeans

model = RDAMeans(32, backend="dense", device="cuda", gpu_mode="dense_rank",
                 gpu_block_rows="auto", time_budget_ms=5000).fit(X)
print(model.gpu_profile_["block_rows"], model.gpu_profile_["gemms"])
```

[使い方](DENSE_GPU_JA.md) · [変更点](RELEASE_NOTES_v0.4.2_JA.md) · [実機検証](release_validation/v042/README.md)

**計算資源に応じた自動設定（v0.4.1で導入）** 従来の学習エンジンと手動設定の初期値を維持します。自動設定を明示的に有効化すると、推定資源上限内でDense/CSR、CPUスレッド数、時間予算を選択します。自動設定の標準ポリシーは `balanced` です。[API](docs/API.md) · [自動設定の仕様](docs/AUTO_CONFIGURATION.md) · [検証結果](release_validation/v041/README.md)。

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

| ポリシー | 自動時間予算の名目下限 | 安全係数 | 参照Train MSEに対する目標相対誤差 |
|---|---:|---:|---:|
| `fast` | 500ms | 1倍 | 5% |
| `balanced` | 2秒 | 1.5倍 | 1% |
| `quality` | 6秒 | 3倍 | 0.1% |

Pilot 08の最終確認では、選択構成ごとの60秒予算の参照結果に対し、各ポリシー54/54条件で目標を達成しました（計162/162、Intel Xeon・利用可能2スレッド・Tesla T4）。未知データでの精度を保証するものではありません。本版の自動設定はCPUを選択し、CSR並列CPU・CUDAハイブリッドは手動指定できます。時間予算は厳密な実時間上限ではなく、メモリ上限は推定値です。明示した数値の時間予算はポリシーに優先し、自動設定上限（標準60秒）は名目下限に優先します。

Quickstartの基本編と密行列のGPU実習は **v0.4.2** を使用します。GPUがない環境でもブロック分割の見積もりを確認できます。過去のCPU・GPU比較実験と統合ベンチマークは再現用にv0.4.0に固定しています。

## Quickstart：手書き数字クラスタリング

| Language / 言語 / 语言 | Google Colab |
|---|---|
| English (EN) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart.ipynb) |
| 日本語 (JA) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart_JA.ipynb) |
| 简体中文 (CN) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart_CN.ipynb) |
| Español (ES) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart_ES.ipynb) |
| Français (FR) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart_FR.ipynb) |
| Other languages / 自動翻訳 / 自动翻译 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Quickstart_Translate.ipynb) |

手書き数字を使ってクラスタリングを学びましょう。クラスタ重心の可視化、クラスタ数の変更、評価、Lloyd・Elkan・MiniBatchKMeans・任意の公式e-meansとの比較を体験できます。任意のCPU・GPU比較編では、既存のv0.4.0比較実験環境を使って密行列・疎行列に対する追加の手法を比較します。基本編はCPUとPyPIだけで実行でき、ZIPやGoogle Driveは不要です。追加の比較編は初期値OFFです。

<a id="other-languages"></a>
### その他の言語

Colabで **Other languages** を開き、CPUランタイムで `fr` や `es` などの言語コードを指定して全セルを実行します。既定はスペイン語（`es`）です。英語原文が対応していればスペイン語とフランス語には内蔵訳を使用します。ほかの言語やモデル指定時は [M2M100 INT8](https://huggingface.co/jncraton/m2m100_418M-ct2-int8) と CTranslate2 でCPU翻訳します。初回のモデル取得は約496 MBです。教材の本文は外部翻訳サービスに送信しません。コードとリンクを保持し、未翻訳の候補があれば `PARTIAL` と表示します。専門用語は利用前に確認してください。READMEはブラウザのページ翻訳も利用できます。

## インストール

Python 3.10以上で、Quickstartと同じv0.4.2をPyPIからインストールできます。

```bash
python -m pip install rda-means==0.4.2
```

リポジトリのサンプルや開発環境を利用する場合は、GitHubからソースを取得します。

```bash
git clone https://github.com/taniokah/rda-means.git
cd rda-means
python -m pip install .
python examples/01_dense.py
```

```python
from sklearn.datasets import load_digits
from rda_means import RDAMeans
X = load_digits().data / 16.0
m = RDAMeans(n_clusters=16, random_state=961501, time_budget_ms=1000)
m.fit(X)
print(m.labels_, m.cluster_centers_.shape, m.mse_, m.time_ms_)
```

`mse_` はSSE/n（次元数では割らない）、`time_budget_ms` はスナップショットの期限であって実時間の強制停止ではありません。JIT・ウォームアップ・事後評価等は別です。CSRはcanonical形式（ソート済み・重複なし）を使用します。CSR並列・GPU版は転置インデックス構築と候補評価を対象にし、移動の確定は逐次のままです。Dense GPU、Dense indexedは未対応で、CPUに黙って切り替えません。

## Colabの実行方法

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taniokah/rda-means/blob/main/notebooks/RDA_means_Unified_Benchmark_Colab_v040.ipynb)

1. 上の Open in Colab ボタンからNotebookを開き、T4等のGPUランタイム（CPUのみも可）を選びます。
2. 初期設定は `MODE="demo"`、`DEVICE="auto"`、`THREADS="auto"`。設定を変更せず上から実行します。
3. セル2でGitHubから自動取得します。ZIPのアップロードは不要です。`REPO_REF="auto"` は正式タグ `v0.4.0` を優先し、タグ作成前は `main` を取得します。手動ZIP方式は `REPO_URL=""` に設定します。ソースのバージョンは自動照合します。Drive利用時はマウントを許可します。
4. 結果ZIPは `MyDrive/RDA-means-benchmark/exports/` に保存されます。自動ダウンロードは無効です。Driveを使わない場合のみ `USE_DRIVE=False` としてください。

| モード | データ数 | seed数 | 時間予算 |
|---|---:|---:|---|
| quickstart | API確認 | 1 | API確認のみ |
| smoke | 2 | 1 | 5/50/500ms |
| demo（標準） | 2 | 1 | 5/50/500/1000/2000ms |
| confirm | 21 | 5 | 5ms〜60秒（7条件） |
| scale | 9 | 5 | 同じ7条件 |
| dataset_check | 30 | 1 | 学習なし |

Demoは限定cap探索による参考比較。Confirm/Scaleの全条件は長時間になります。時間予算は比較実験全体の所要時間ではありません。初期設定では全データセットを可視化します。`PLOT_MAX_DATASETS` で表示数を絞れます。旧版の結果の再開には旧ソースと同一実験契約を使用してください。

## A100での検証結果（v0.3.3）

代表4データセット、固定5シード961501〜961505、2初期化、37構成。Series Aは740/740ジョブ、59,388生レコード、6,995採用レコード、共通入力40/40です。全21データセットではなくConfirmの部分集合です。今回のRC1の新規GPU実測ではありません。

[実測CSV・全4データセット×両初期化の再描画](results/a100_fixed5_v033/README.md)を収録しています。Series Bは別プロトコルで分離しています。学習ソースに関する83ファイルの旧実験契約ハッシュはv0.3.3ソースと一致。RC1ではバージョン、RUN_ID接頭辞、可視化初期値のみを変更しました。全30データセット・固定5シード、旧探索との精度同等性、GPU実機での監視打切り後の自動再開、RC1の全条件検証は未完了です。v0.4.0のGitHub CPU CIとZIP方式のColab T4 Demoは成功しています。GitHub自動取得もColab実機で確認済みです（commit `b0ab8409e47512b5b17e5d22ec99b9a159737531`）。

### 代表的な比較グラフ

Gaussian（Dense）と人工CSR、k-means++初期化。v0.3.3のA100実験に基づく図です。実行可能性と評価上の制約は実験結果のREADMEを参照してください。

| Dense Gaussian | Synthetic CSR |
| --- | --- |
| ![Gaussian benchmark](results/a100_fixed5_v033/plots/kmeanspp/03_gauss_n5000_d96_k64_mse.png) | ![CSR benchmark](results/a100_fixed5_v033/plots/kmeanspp/05_csr_n4000_d512_k16_p01_mse.png) |

## ライセンス・引用

オリジナルの実装と付属文書は[MIT License](LICENSE)に基づき配布します。外部ライブラリ・データセットには各利用条件が適用されます。[NOTICE](NOTICE.md)と[依存関係一覧](docs/THIRD_PARTY_REVIEW.md)を参照してください。

**現行版（v0.4.2）**

この版を使用した場合は[バージョン固有のDOI](https://doi.org/10.5281/zenodo.25193976)を引用してください。 [GitHubリリース](https://github.com/taniokah/rda-means/releases/tag/v0.4.2) · [CITATION.cff](CITATION.cff) · [全バージョン共通のDOI](https://doi.org/10.5281/zenodo.25108292)

> Tanioka, H. (2026). *RDA-means: Relocation with Delta Updates and Annealing* (v0.4.2) [Software]. Zenodo. <https://doi.org/10.5281/zenodo.25193976>.

**旧版（v0.4.0）。**

> Hiroki Tanioka. RDA-means: Relocation with Delta Updates and Annealing. Version 0.4.0. Research software, 2026. Zenodo. <https://doi.org/10.5281/zenodo.25108293>.
