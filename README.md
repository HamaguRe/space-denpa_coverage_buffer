# バッファを活用した地磁気センサのオンライン較正

宇宙電波実験室の記事内で使用したプログラムです。
楕円体フィッティングに適した地磁気計測値だけをバッファ（CoverageBuffer）に保持して、3軸地磁気センサのオフセット及び補正行列をオンラインで推定します。

当該記事：[バッファを活用した地磁気センサのオンライン較正（宇宙電波実験室）](https://space-denpa.jp/2026/04/12/present-coveragebuffer/)

## 内容

* src/buffer.rs：CoverageBuffer（較正に使う計測値の選別と保持）
* src/confidence.rs：楕円体フィッティング前後の信頼度（事前評価・事後評価）
* src/calibrator.rs：最小二乗法による楕円体フィッティング
* src/main.rs：実機データを読み込んでオンライン較正を行うシミュレーション
* magnetic_data/data-set_1.csv：満遍なく分布した実機データ
* magnetic_data/data-set_2.csv：局所的に偏った実機データ

記事の実験ではバッファを16点とし、事前評価の閾値を0.2、事後評価の閾値を0.6に設定しています。
`src/main.rs` の `DATA_PATH` を切り替えると、バッファのスナップショットを出力するステップも切り替わります。

| DATA_PATH | サンプル数 | 初回採用ステップ | スナップショットのステップ |
| --- | ---: | ---: | --- |
| `DATA_SET_1`（既定） | 4,478 | 796 | 500、800、2000、4000 |
| `DATA_SET_2` | 9,765 | 3517 | 1000、3600、6000、9000 |

## 実行方法

```
$ git clone https://github.com/HamaguRe/space-denpa_coverage_buffer
$ cd space-denpa_coverage_buffer
$ cargo run && python3 data_plot.py
```

## 実行結果

以下は `data-set_1.csv` の結果を示す記事掲載図です。`data_plot.py` では同じ計算結果を簡易表示します。記事では初回採用以降の補正済みデータを右図に示し、スナップショットには生の計測点と全データから求めた参照楕円体を描いています。

![較正結果](./figures/sim-result1_points.png)

![推定パラメータの時系列変化](./figures/sim-result1_parameters.png)

![バッファ内データのスナップショット](./figures/sim-result1_snapshot.png)
