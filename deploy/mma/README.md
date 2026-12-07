# DCR Reform for tosu

Copy the `DCR-Reform-tosu` folder from `DCR-Reform-tosu.zip` into tosu's configured counters directory (`static/` by default). If you installed an earlier bundle, rename its `DCR Reform for tosu` folder to `DCR-Reform-tosu` and update any saved overlay URLs to `/DCR-Reform-tosu/`. The space-free folder name lets tosu route WebSocket settings to the counter.

## 切换难度算法 / Switch estimator

1. 打开 [tosu Dashboard](http://127.0.0.1:24050/)，找到 **DCR Reform**，点击这张卡片上的 **Settings**。 Open **Settings** on the **DCR Reform** card in the tosu dashboard.
2. 向下找到 **Estimator Algorithm**，选 **Sunny**、**DCR** 或 **CM3P_ext**。 Scroll to **Estimator Algorithm** and select a method.
3. 点击设置窗口底部的 **Update settings**，在确认窗口里点击 **确定**。左上角的标签会显示 **Sunny**、**DCR** 或 **CM3P**。 Click **Update settings** at the bottom of the dialog and confirm. The top-left badge shows the active method.

若想恢复右侧五格，把同一窗口的 **Top-right Content** 设为 **Difficulty**。五格从下往上对应 `low`、`low/mid`、`mid`、`mid/high`、`high`。右上角按段位中心值减 3.5 编号，校准值 `7.45` 和 `7.55` 都显示为 `Reform 4 mid`，校准值 `8.00` 进入 `Reform 5 low`。

The Full P4 s1 build uses the D 1M checkpoint (a20d E1+E3), stacked with MinaCalc MSD, Sunny, `log1p(n_notes)`, OD, and `log(hit_length)` for DCR. CM3P_ext uses the H4c train-only linear head over CM3P, MSD and Sunny. Sunny also remains available as a standalone method. Each method has a Reform calibration.

Sunny and covered 1.0× charts work from the tables and calibration shipped with the ZIP. DCR can also calculate an uncached 4K .osu chart. It loads the bundled INT8 ONNX encoder and MLP into a worker on demand and releases the worker when calculation finishes. The worker calculates D first, then applies the frozen ext5 linear stack. It uses MMA's bundled Etterna 0.72.3 WASM for local MSD. Its results can differ slightly from the original PyTorch and native MinaCalc precomputation. CM3P_ext uses the bundled score table.

## Calculate an uncached chart

At osu! song select or results, click **Calculate difficulty** or press **Alt+C** while the page has keyboard focus. With a click-through overlay, use [Browser controls](http://127.0.0.1:24050/DCR-Reform-tosu/?control=1). The plugin performs inference locally and caches the score in IndexedDB by chart MD5, rate, and model version. Reloading or using another tab on the same origin and browser profile reuses that score.

DCR supports rate changes from 0.5× to 2.0× for supported 4K osu!mania charts. The ZIP contains the model and runtime required for calculation.

## Build

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m deploy.mma.h4c_release --device cpu
OMP_NUM_THREADS=2 python -m deploy.mma.browser_export
python -m deploy.mma.build
```

The first command verifies the D checkpoint SHA-256, scores all 117 Reform anchors and fits the existing monotone spline on the new raw scores. The default DCR table covers the published validation and test exports plus Reform charts. Pass `--full --device cuda` to additionally score checksum-verified whitelist charts with local files and benchmark feature data. This may take substantial compute. The calibrated D checkpoint SHA-256 is `a21245dacacf9c6b546e808f8a38a730c16bb8c274d256e845b01f14edd5711c`. To regenerate the linear parameters independently, run `python -m deploy.mma.h4c_heads`. It reads ext5 from the checkpoint, recovers the H4c CM3P head from training predictions and checks both against the published per-chart scores.

Published charts use the benchmark's API `hit_length`. When that value is unavailable, including on-demand charts and manual Reform splits, active length is estimated from the interval between first and last note starts, minus chart breaks. The browser uses the rate-adjusted chart for length and inference. Official standalone anchors are included in the game lookup. Manual splits are used in the offline calibration and CSV.

The builder applies the integration and performance patches to the pinned MMA tree. It writes the ZIP and the unpacked counter under `data/reform/mma_release_browser/` by default. The performance-only preview uses `python -m deploy.mma.build --legacy-preview --out data/reform/mma_performance_preview`. Its manifest identifies it as `legacy-performance-preview`. It provides the precomputed scores of the earlier models.

## Windows performance check

Use the same host, viewport size, chart and estimator for both runs. Close the other overlay instance during each measurement. From a fresh counter configuration, sample idle on the song selection screen and then sample the same gameplay section after the analysis worker has had ten seconds to exit. For an existing configuration, set **Card Body Content** to **None** and turn off **Floating Triangles Animation**, **Cover Art Background**, **Metadata Marquee**, **Vibro Detection**, the SV detector and **Improve Sunny LN Estimation** to compare the lean defaults. These options remain available in Settings. The optional graph follows tosu song-time updates.

## 在另一台机器上对照

按 Reform Dan CSV 中的 `beatmap_id`、`osu_md5` 和 `rate` 找到相同谱面，关闭改变倍速或谱面内容的 mod。对照标为 `in_game` 的行，比较三个方法的 `*_display` 和 `*_right_label`。标为 `offline_marathon_split` 的行是用于校准的单曲拆分。

安装后刷新叠加层，从 [tosu 本地 manifest](http://127.0.0.1:24050/DCR-Reform-tosu/reform-data/manifest.json) 查看 `release`，它应与 CSV 的 `release_id` 一致。若标签仍旧，核对安装目录中 `js/reform/core.js` 的 SHA-256 与 `client_core_sha256`。

```sh
node deploy/mma/export_chart_values.mjs \
  data/reform/mma_release_browser/DCR-Reform-tosu \
  data/reform/mma_release_browser/reform_dan_chart_values.csv \
  data/reform/mma_h4c/raw_scores.csv
```
