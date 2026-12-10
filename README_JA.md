# RDA-means v0.4.0 RC1 — 公開候補版

Relocation with Delta Updates and Annealing（逐次移動・差分更新・焼きなまし）。Dense/CSR、CPU、実験的CSR並列・CUDAハイブリッドを1つのPython APIで利用できます。**公開承認前の候補版**です。学習エンジンと評価規則はv0.3.3から凍結しています。Python上のバージョン表記は `0.4.0rc1` です。

[英語README](README.md) · [API](docs/API.md) · [比較実験仕様](docs/BENCHMARK.md) · [公開チェックリスト](docs/RELEASE_CHECKLIST.md)

## インストール

展開したソースのルートで実行します。Python 3.10以上。比較実験の対象環境はLinux/Colabです。PyPIへの公開はまだ行っていません。

```bash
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

1. `notebooks/RDA_means_Unified_Benchmark_Colab_v040rc1.ipynb` を開き、T4等のGPUランタイム（CPUのみも可）を選びます。
2. 初期設定は `MODE="demo"`、`DEVICE="auto"`、`THREADS="auto"`。設定を変更せず上から実行します。
3. セル2で `RDA-means-v0.4.0-rc1.zip` をアップロードします。ソースのバージョンは自動照合します。Drive利用時はマウントを許可します。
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

[実測CSV・全4データセット×両初期化の再描画](results/a100_fixed5_v033/README.md)を収録しています。Series Bは別プロトコルで分離しています。学習ソースに関する83ファイルの旧実験契約ハッシュはv0.3.3ソースと一致。RC1ではバージョン、RUN_ID接頭辞、可視化初期値のみを変更しました。全30データセット・固定5シード、旧探索との精度同等性、GPU実機での監視打切り後の自動再開、RC1のColab実機、GitHub CIは未検証です。

## ライセンス・引用

過去の公開特許の発明者と原出願人（株式会社ジャストシステム）は [NOTICE.md](NOTICE.md) に記載しました。2026年12月10日に著者から公開済み特許以外の権利関係に問題はないとの申告がありました。特許の正式な経過・請求項とライセンスの最終承認は未確認です。


MIT候補文書とCITATION.cff草案は `docs/` にあります。旧ConceptBase由来コード、所属機関・旧勤務先の権利、外部ライブラリとデータの利用条件を確認し、権利者・著者・URLを承認するまでは公開しません。GitHubへのアップロードやPyPI公開は未実施です。
