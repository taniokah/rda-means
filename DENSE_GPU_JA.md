# rda-means v0.4.2　密行列のGPUブロック自動調整

## 導入

Python 3.10以上と、GPU利用時は互換性のあるCUDA環境とCuPyが必要です。GitHub Releasesからwheelをダウンロードした場合は、保存先で次を実行します。

```sh
python -m pip install ./rda_means-0.4.2-py3-none-any.whl
```

ソースからインストールする場合は `python -m pip install .` を使います。旧版を読み込んだノートブックでは、インストール後にランタイムを再起動してください。

## 使い方

```python
import numpy as np
import rda_means

assert rda_means.__version__ == "0.4.2"
X = np.random.default_rng(7).normal(size=(8193, 32))
model = rda_means.RDAMeans(
    n_clusters=16,
    backend="dense",
    device="cuda",
    gpu_mode="dense_rank",
    gpu_block_rows="auto",
    max_gpu_memory_mb=1024,
    time_budget_ms=5000,
    n_threads=1,
).fit(X)

report = model.get_execution_report()
print(report["gpu_block_plan"])
print(report["gpu_profile"])
```

- `gpu_block_rows="auto"` が既定です。1行は訓練サンプル1件に対応します。4,096行や8,192行を超えても推定予算内なら全行をまとめて処理します。
- `gpu_block_rows=4096` や `8192` は1回に処理する行数の上限です。予算に余裕がある場合は従来の分割を再現します。厳密な固定指定ではなく、メモリ不足時は上限より小さくなります。
- `max_gpu_memory_mb` は今回の追加作業領域に適用する任意上限です。単位はMiB（1,048,576バイト）です。未指定でも空き容量と既存のメモリプール上限を参照します。
- 対象は密行列の `dense` と `dense_rank` です。前者はスコア計算、後者はさらに初期割当と貪欲探索・修復の候補選択をGPUで行います。移動の確定、逐次更新、温度制御は従来のCPU処理を維持しています。
- 既定のデバイスはCPUです。`device="auto"` のCPU優先規則、Dense / CSR選択、疎行列処理は従来どおりです。数値の行数上限は密行列のGPU実行で指定してください。

## ブロック行数の決め方

空きVRAMの70%を上限に、利用者が指定した追加メモリ上限と、既存の既定メモリプール上限から使用中の量を引いた残りを照合し、有効な制約の最小値を使います。公開APIはエンジン実行直前にも空き容量を調べます。既定プールの上限は実行後に復元します。

N は訓練件数、d は特徴次元数、K はクラスタ数、B は1ブロックの行数です。次の数値はすべてバイト単位の見積もりです。

| 項目 | 計算方法 |
|---|---|
| 共通領域 F | 24 × K × d ＋ 32 × K ＋ 16 MiB |
| スコア等の1行分 R | dense は 8 × K、dense_rank は 64 × K ＋ 32 |
| 入力を常駐する場合 | F ＋ 12 × N × d ＋ B × R |
| 分割転送する場合 | F ＋ B × (8 × d ＋ R) |

常駐方式では単精度と倍精度の入力を保持します。分割転送方式では現在のブロックだけを転送し、倍精度を基準に見積もります。各方式で予算と行数上限を満たす最大の B を求め、N を B で割って切り上げたブロック数が小さい方を選びます。同数なら再転送を避けるため常駐方式を優先します。70%と作業領域の係数は実装上の見積もりです。全GPUでの最速値や厳密なピーク使用量を表す値ではありません。

GPUのブロック確保に失敗すると、常駐入力を解放して分割転送に移り、必要に応じて行数を半減しながら失敗した位置から再試行します。1行も収まらない場合や重心を配置できない場合は ResourceLimitError を返します。GPUの指定を黙ってCPUに切り替える処理はありません。対象外のCUDAエラーは呼び出し側に通知します。

## 計測値の読み方

| 項目 | 意味 |
|---|---|
| gpu_block_plan | 公開APIが実行前に決めた初期計画 |
| gpu_profile.block_rows | 最終的に使った1ブロックの行数上限 |
| blocks_per_call | 最終行数上限から求める、候補評価1回あたりの予定ブロック数 |
| input_strategy | resident は常駐、stream は分割転送 |
| estimated_vram_bytes / vram_budget_bytes | 見積もりと有効予算。実測ピークではありません |
| calls / gemms | 候補評価回数と実行した行列積の回数 |
| completed_blocks / oom_retries | 完了ブロック数と確保失敗後の再試行回数 |
| h2d_bytes / d2h_bytes | ホストとGPUの間で記録した方向別の転送量 |

再試行がなければ通常 gemms は calls × blocks_per_call と一致します。再試行が起きた場合は初期計画と最終計画が異なることがあります。分割転送は転送量が増える場合があります。GPUのメモリプール以外の確保や同時利用もあるため、プロセス全体の使用量を厳密に保証する仕組みではありません。

## 検証

```sh
python -m pip install pytest pandas
python -m pytest -q tests
python examples/05_cuda_dense.py
python release_validation/v042/auto_blocks.py --pilot --out results/pilot
python release_validation/v042/auto_blocks.py --out results/full
```

最後の3コマンドは実GPUが必要です。[G4用ノートブック](notebooks/RDA_v0.4.2_G4_verify.ipynb)を使う場合はwheelと比較コードが内蔵されています。試走は10組で160回、本計測は150組で2,400回です。訓練件数4,096、4,097、8,192、8,193、16,385件で、同じ初期重心からCPUとGPUの3設定を比較します。固定仕事量は再加熱20回です。4反復で実行順を循環させ、初期重心作成とウォームアップを計時から除きます。旧データと時間を混ぜず、同一ホストの対応比を取ります。照合用のCPU指紋は `python release_validation/v042/make_reference.py --out reference_new.csv` で再生成できます。

[v0.4.2 の実測結果](release_validation/v042/README.md)では、GPU 1,800回で最終重心と保存履歴のハッシュ、訓練・検証・テスト誤差がCPUと一致しました。GPU行列積の形状によって丸め誤差が変わる場合があります。制限時間方式では同じ時間で進む探索量も変わるため、すべての実行での完全一致や高速化は保証できません。
