# VSRG Dan benchmark — 5-fold chart-group LOCV, linear calibration only

Calibration: expected ~ a + b * d_m, fitted on 4 folds, applied out-of-fold.
No isotonic calibration is used.

| method | n | MAE | RMSE | bias | Spearman | Kendall | MAE 95% CI |
|---|---:|---:|---:|---:|---:|---:|---|
| F180_L linear | 1382 | 0.7940 | 1.0499 | -0.0004 | 0.8766 | 0.7486 | [0.7597, 0.8319] |
| RM_L linear | 1382 | 0.8095 | 1.0727 | -0.0007 | 0.8670 | 0.7345 | [0.7730, 0.8480] |
| sunny_linear | 1382 | 0.6560 | 0.8715 | -0.0002 | 0.9080 | 0.7931 | [0.6287, 0.6874] |
| msd_linear | 1382 | 0.9143 | 1.2349 | -0.0008 | 0.7923 | 0.6465 | [0.8723, 0.9559] |
| sunny_msd_linear | 1382 | 0.6568 | 0.8642 | -0.0006 | 0.9021 | 0.7856 | [0.6297, 0.6883] |

Raw (uncalibrated) difficulty ordering:

- **F180_L**: Spearman 0.8766, Kendall 0.7485
- **RM_L**: Spearman 0.8669, Kendall 0.7347
