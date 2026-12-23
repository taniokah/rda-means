# RDA-means v0.4.3　CPU での転置索引の自動選択

既定の `csr_index="auto"` は、学習に CSR が使われる場合に転置索引の内部表現を選びます。入力の Dense／CSR を選ぶ `backend` とは独立に機能します。

| 対象 | 自動選択 |
|---|---|
| 標準CPU、非負のCSR、クラスタ数128以上 | `packed`（RDA-C、連続配置） |
| 標準CPU、クラスタ数128未満または負値あり | `linked`（RDA-I、連結リスト） |
| CPUの明示的な索引並列処理、CSRのCUDA処理 | 従来の連結リスト |
| Dense | 対象外 |

```python
from rda_means import RDAMeans

# X は正規化済みの scipy.sparse.csr_matrix を想定
model = RDAMeans(256, backend="csr", csr_index="auto",
                 time_budget_ms=5000).fit(X)
print(model.selected_csr_index_)
print(model.get_execution_report()["csr_index_reason"])
```

`csr_index="linked"` で従来方式に固定できます。`"packed"` の明示指定は非負の標準CPU CSRに限定されます。両方式を明示指定するときは `backend="csr"` を推奨します。Denseへの変換を許す設定でDenseが選ばれた場合、明示的な索引指定はエラーになります。

128は3文書集合で安定して連続配置が優勢になった最小の測定点です。64では測定により順位が変わり、65〜127は未測定です。入力の分布や装置が変われば分岐点も変わり得ます。連続走査と転置索引の選択は含みません。移動評価とゼロクリアを融合する実験版は採用していません。

同じ処理量での照合結果を[検証記録](release_validation/v043/README.md)に掲載しました。時間制限を指定した場合は反復回数や返却される重心が変わる可能性があります。GPU、Denseの計算規則と時間予算の回帰係数に変更はありません。

## 比較実験

インストール後に `python -m rda_means.paper --out runs/quick` を実行すると、Smartigan、k-sumsの2規則などを密・疎入力で比較できます。追加依存関係はリポジトリ直下で `python -m pip install ".[paper]"` を実行して導入します。[再現手順](benchmarks/paper/README.md)と[検証記録](release_validation/v043/PAPER.md)を参照してください。

論文当時の手順では、実験ごとに元の版と時間の定義を維持します。v0.4.3での比較は途中解の取得時刻と関数が戻るまでの時間を両方記録します。
