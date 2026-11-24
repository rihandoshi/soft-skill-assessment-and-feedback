# Evaluation report

Generated 2026-11-07 22:22 by `evaluate_metrics.py`.

Predictions: `preds_v3_pm.csv`, `preds_v3_nopm.csv`

Protocol: team split by `user_no` (train/val/test user lists in `RecruitView2/Split Dataset/`). Train rows are out-of-fold predictions; calibration, tertile cut-offs and the length-only baseline are fitted on train rows only. CIs are 95% bootstrap over people (1000 resamples).

## How to read the columns

- **Pearson / Spearman**: correlation of prediction with label.
- **beyond length**: partial Pearson controlling for log(video length) - what the model adds beyond answer length.
- **length only**: Pearson of -log(video length) alone on the same rows (the baseline to beat).
- **within person**: does the model rank one person's answers correctly? (centred on each person's mean)
- **person level**: correlation of per-person mean prediction vs mean label.
- **R2 / RMSE / MAE**: after a linear calibration fitted on train; R2 len-only is the same for the length baseline.
- **AUC low / high**: separating the bottom / top third of labels (0.5 = chance).
- **acc3 / bacc3**: 3-class (tertile) accuracy and balanced accuracy; majority = always predicting the most common class.

## Headline: column chosen on VAL, reported on TEST

| target | file / prediction | VAL Pearson | TEST Pearson | 95% CI | Spearman | beyond length | length only | within person |
|---|---|---|---|---|---|---|---|---|
| answer_score | preds_v3_pm / pred_composite | 0.392 | 0.459 | [0.28, 0.63] | 0.438 | 0.214 | 0.452 | 0.150 |
| confidence_score | preds_v3_pm / pred_composite | 0.414 | 0.475 | [0.32, 0.60] | 0.462 | 0.258 | 0.434 | 0.156 |
| extraversion | preds_v3_nopm / pred_composite | 0.357 | 0.385 | [0.24, 0.51] | 0.415 | 0.171 | 0.383 | 0.137 |
| facial_expression | preds_v3_pm / pred_composite | 0.397 | 0.434 | [0.29, 0.56] | 0.434 | 0.207 | 0.420 | 0.143 |
| interview_score | preds_v3_pm / pred_composite | 0.408 | 0.493 | [0.36, 0.62] | 0.484 | 0.266 | 0.455 | 0.190 |
| overall_performance | preds_v3_pm / pred_overall_performance | 0.433 | 0.452 | [0.29, 0.58] | 0.471 | 0.173 | 0.471 | 0.084 |
| speaking_skills | preds_v3_pm / pred_speaking_skills | 0.383 | 0.423 | [0.29, 0.52] | 0.431 | 0.200 | 0.403 | 0.184 |

The choice is made on VAL only, so the TEST numbers are an honest estimate.

## `preds_v3_pm.csv`

### `pred_composite`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| confidence_score | train_oof | 1394 | 231 | 0.382 | [0.31, 0.45] | 0.429 | 0.223 | 0.345 | 0.110 | 0.586 |
| confidence_score | val | 319 | 49 | 0.414 | [0.27, 0.52] | 0.391 | 0.288 | 0.320 | 0.136 | 0.657 |
| confidence_score | test | 298 | 51 | 0.475 | [0.32, 0.60] | 0.462 | 0.258 | 0.434 | 0.156 | 0.709 |
| speaking_skills | train_oof | 1394 | 231 | 0.361 | [0.30, 0.42] | 0.394 | 0.183 | 0.357 | 0.080 | 0.586 |
| speaking_skills | val | 319 | 49 | 0.374 | [0.27, 0.49] | 0.459 | 0.226 | 0.326 | 0.057 | 0.599 |
| speaking_skills | test | 298 | 51 | 0.409 | [0.27, 0.52] | 0.412 | 0.186 | 0.403 | 0.187 | 0.656 |
| answer_score | train_oof | 1394 | 231 | 0.394 | [0.33, 0.46] | 0.428 | 0.173 | 0.425 | 0.101 | 0.603 |
| answer_score | val | 319 | 49 | 0.392 | [0.28, 0.50] | 0.426 | 0.216 | 0.370 | 0.128 | 0.623 |
| answer_score | test | 298 | 51 | 0.459 | [0.28, 0.63] | 0.438 | 0.214 | 0.452 | 0.150 | 0.717 |
| facial_expression | train_oof | 1394 | 231 | 0.365 | [0.30, 0.43] | 0.384 | 0.195 | 0.349 | 0.058 | 0.590 |
| facial_expression | val | 319 | 49 | 0.397 | [0.26, 0.51] | 0.401 | 0.226 | 0.367 | 0.100 | 0.622 |
| facial_expression | test | 298 | 51 | 0.434 | [0.29, 0.56] | 0.434 | 0.207 | 0.420 | 0.143 | 0.731 |
| overall_performance | train_oof | 1394 | 231 | 0.389 | [0.33, 0.45] | 0.442 | 0.199 | 0.387 | 0.135 | 0.600 |
| overall_performance | val | 319 | 49 | 0.425 | [0.29, 0.55] | 0.480 | 0.237 | 0.403 | 0.163 | 0.686 |
| overall_performance | test | 298 | 51 | 0.460 | [0.26, 0.59] | 0.472 | 0.195 | 0.471 | 0.079 | 0.712 |
| extraversion | train_oof | 1394 | 231 | 0.358 | [0.29, 0.43] | 0.378 | 0.209 | 0.320 | 0.104 | 0.556 |
| extraversion | val | 319 | 49 | 0.324 | [0.21, 0.44] | 0.393 | 0.205 | 0.268 | 0.099 | 0.488 |
| extraversion | test | 298 | 51 | 0.394 | [0.24, 0.52] | 0.421 | 0.183 | 0.383 | 0.121 | 0.649 |
| interview_score | train_oof | 1394 | 231 | 0.354 | [0.29, 0.41] | 0.404 | 0.155 | 0.379 | 0.077 | 0.572 |
| interview_score | val | 319 | 49 | 0.408 | [0.30, 0.50] | 0.396 | 0.238 | 0.370 | 0.168 | 0.673 |
| interview_score | test | 298 | 51 | 0.493 | [0.36, 0.62] | 0.484 | 0.266 | 0.455 | 0.190 | 0.693 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| confidence_score | train_oof | 0.146 | 0.119 | 1.038 | 0.697 | 0.722 | 0.712 | 0.481 | 0.481 | 0.334 |
| confidence_score | val | 0.169 | 0.102 | 0.937 | 0.644 | 0.679 | 0.668 | 0.455 | 0.461 | 0.408 |
| confidence_score | test | 0.224 | 0.188 | 0.799 | 0.590 | 0.765 | 0.711 | 0.480 | 0.488 | 0.383 |
| speaking_skills | train_oof | 0.130 | 0.128 | 1.224 | 0.788 | 0.702 | 0.694 | 0.458 | 0.458 | 0.334 |
| speaking_skills | val | 0.134 | 0.105 | 1.086 | 0.690 | 0.725 | 0.750 | 0.492 | 0.498 | 0.389 |
| speaking_skills | test | 0.164 | 0.162 | 1.116 | 0.694 | 0.699 | 0.707 | 0.453 | 0.466 | 0.433 |
| answer_score | train_oof | 0.155 | 0.180 | 1.135 | 0.745 | 0.707 | 0.709 | 0.468 | 0.468 | 0.334 |
| answer_score | val | 0.138 | 0.130 | 1.003 | 0.660 | 0.702 | 0.710 | 0.451 | 0.459 | 0.379 |
| answer_score | test | 0.210 | 0.190 | 0.863 | 0.636 | 0.716 | 0.732 | 0.510 | 0.512 | 0.362 |
| facial_expression | train_oof | 0.133 | 0.122 | 1.110 | 0.732 | 0.699 | 0.689 | 0.475 | 0.475 | 0.334 |
| facial_expression | val | 0.151 | 0.134 | 0.962 | 0.670 | 0.681 | 0.688 | 0.476 | 0.473 | 0.357 |
| facial_expression | test | 0.179 | 0.172 | 0.959 | 0.660 | 0.736 | 0.701 | 0.470 | 0.472 | 0.356 |
| overall_performance | train_oof | 0.152 | 0.149 | 1.149 | 0.754 | 0.727 | 0.712 | 0.476 | 0.476 | 0.334 |
| overall_performance | val | 0.176 | 0.161 | 1.029 | 0.645 | 0.712 | 0.773 | 0.524 | 0.527 | 0.382 |
| overall_performance | test | 0.210 | 0.221 | 0.918 | 0.634 | 0.731 | 0.753 | 0.500 | 0.503 | 0.369 |
| extraversion | train_oof | 0.128 | 0.103 | 1.052 | 0.707 | 0.690 | 0.687 | 0.460 | 0.460 | 0.334 |
| extraversion | val | 0.103 | 0.068 | 0.971 | 0.612 | 0.693 | 0.685 | 0.476 | 0.479 | 0.376 |
| extraversion | test | 0.153 | 0.146 | 0.951 | 0.611 | 0.717 | 0.696 | 0.473 | 0.477 | 0.369 |
| interview_score | train_oof | 0.125 | 0.144 | 1.228 | 0.783 | 0.697 | 0.712 | 0.458 | 0.458 | 0.334 |
| interview_score | val | 0.165 | 0.134 | 0.965 | 0.664 | 0.666 | 0.706 | 0.448 | 0.451 | 0.389 |
| interview_score | test | 0.236 | 0.196 | 0.848 | 0.589 | 0.756 | 0.740 | 0.513 | 0.525 | 0.416 |

### `pred_confidence_score`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| confidence_score | train_oof | 1394 | 231 | 0.371 | [0.30, 0.44] | 0.416 | 0.223 | 0.345 | 0.115 | 0.563 |
| confidence_score | val | 319 | 49 | 0.384 | [0.24, 0.50] | 0.359 | 0.251 | 0.320 | 0.104 | 0.619 |
| confidence_score | test | 298 | 51 | 0.476 | [0.31, 0.60] | 0.465 | 0.269 | 0.434 | 0.167 | 0.709 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| confidence_score | train_oof | 0.138 | 0.119 | 1.043 | 0.703 | 0.716 | 0.702 | 0.481 | 0.481 | 0.334 |
| confidence_score | val | 0.146 | 0.102 | 0.950 | 0.654 | 0.663 | 0.646 | 0.464 | 0.464 | 0.408 |
| confidence_score | test | 0.224 | 0.188 | 0.799 | 0.586 | 0.763 | 0.707 | 0.490 | 0.503 | 0.383 |

### `pred_speaking_skills`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| speaking_skills | train_oof | 1394 | 231 | 0.327 | [0.25, 0.40] | 0.370 | 0.144 | 0.357 | 0.088 | 0.526 |
| speaking_skills | val | 319 | 49 | 0.383 | [0.29, 0.50] | 0.467 | 0.241 | 0.326 | 0.076 | 0.611 |
| speaking_skills | test | 298 | 51 | 0.423 | [0.29, 0.52] | 0.431 | 0.200 | 0.403 | 0.184 | 0.682 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| speaking_skills | train_oof | 0.107 | 0.128 | 1.240 | 0.794 | 0.691 | 0.688 | 0.451 | 0.451 | 0.334 |
| speaking_skills | val | 0.140 | 0.105 | 1.083 | 0.689 | 0.731 | 0.753 | 0.505 | 0.512 | 0.389 |
| speaking_skills | test | 0.164 | 0.162 | 1.116 | 0.677 | 0.703 | 0.721 | 0.480 | 0.491 | 0.433 |

### `pred_answer_score`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| answer_score | train_oof | 1394 | 231 | 0.415 | [0.35, 0.48] | 0.450 | 0.186 | 0.425 | 0.119 | 0.629 |
| answer_score | val | 319 | 49 | 0.383 | [0.26, 0.49] | 0.422 | 0.192 | 0.370 | 0.114 | 0.612 |
| answer_score | test | 298 | 51 | 0.440 | [0.23, 0.61] | 0.419 | 0.164 | 0.452 | 0.148 | 0.689 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| answer_score | train_oof | 0.173 | 0.180 | 1.123 | 0.739 | 0.715 | 0.723 | 0.479 | 0.479 | 0.334 |
| answer_score | val | 0.129 | 0.130 | 1.008 | 0.665 | 0.704 | 0.718 | 0.448 | 0.455 | 0.379 |
| answer_score | test | 0.190 | 0.190 | 0.874 | 0.641 | 0.706 | 0.724 | 0.480 | 0.480 | 0.362 |

### `pred_facial_expression`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| facial_expression | train_oof | 1394 | 231 | 0.356 | [0.28, 0.42] | 0.371 | 0.187 | 0.349 | 0.049 | 0.584 |
| facial_expression | val | 319 | 49 | 0.390 | [0.26, 0.49] | 0.397 | 0.230 | 0.367 | 0.070 | 0.621 |
| facial_expression | test | 298 | 51 | 0.425 | [0.27, 0.56] | 0.410 | 0.193 | 0.420 | 0.121 | 0.718 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| facial_expression | train_oof | 0.127 | 0.122 | 1.114 | 0.734 | 0.690 | 0.685 | 0.461 | 0.461 | 0.334 |
| facial_expression | val | 0.148 | 0.134 | 0.964 | 0.676 | 0.684 | 0.681 | 0.473 | 0.470 | 0.357 |
| facial_expression | test | 0.175 | 0.172 | 0.961 | 0.664 | 0.718 | 0.687 | 0.460 | 0.466 | 0.356 |

### `pred_overall_performance`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| overall_performance | train_oof | 1394 | 231 | 0.399 | [0.34, 0.46] | 0.456 | 0.199 | 0.387 | 0.146 | 0.612 |
| overall_performance | val | 319 | 49 | 0.433 | [0.32, 0.56] | 0.482 | 0.230 | 0.403 | 0.170 | 0.694 |
| overall_performance | test | 298 | 51 | 0.452 | [0.29, 0.58] | 0.471 | 0.173 | 0.471 | 0.084 | 0.701 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| overall_performance | train_oof | 0.159 | 0.149 | 1.144 | 0.750 | 0.731 | 0.721 | 0.480 | 0.480 | 0.334 |
| overall_performance | val | 0.183 | 0.161 | 1.025 | 0.641 | 0.707 | 0.777 | 0.520 | 0.524 | 0.382 |
| overall_performance | test | 0.204 | 0.221 | 0.921 | 0.637 | 0.736 | 0.752 | 0.493 | 0.500 | 0.369 |

### `pred_extraversion`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| extraversion | train_oof | 1394 | 231 | 0.343 | [0.27, 0.41] | 0.364 | 0.208 | 0.320 | 0.121 | 0.525 |
| extraversion | val | 319 | 49 | 0.321 | [0.20, 0.43] | 0.382 | 0.213 | 0.268 | 0.117 | 0.478 |
| extraversion | test | 298 | 51 | 0.390 | [0.25, 0.51] | 0.426 | 0.193 | 0.383 | 0.135 | 0.632 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| extraversion | train_oof | 0.117 | 0.103 | 1.059 | 0.712 | 0.683 | 0.681 | 0.466 | 0.466 | 0.334 |
| extraversion | val | 0.102 | 0.068 | 0.971 | 0.615 | 0.683 | 0.676 | 0.480 | 0.481 | 0.376 |
| extraversion | test | 0.149 | 0.146 | 0.953 | 0.620 | 0.710 | 0.698 | 0.480 | 0.482 | 0.369 |

### `pred_interview_score`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| interview_score | train_oof | 1394 | 231 | 0.347 | [0.28, 0.41] | 0.399 | 0.142 | 0.379 | 0.057 | 0.575 |
| interview_score | val | 319 | 49 | 0.407 | [0.29, 0.50] | 0.402 | 0.235 | 0.370 | 0.143 | 0.682 |
| interview_score | test | 298 | 51 | 0.481 | [0.33, 0.62] | 0.465 | 0.252 | 0.455 | 0.182 | 0.681 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| interview_score | train_oof | 0.121 | 0.144 | 1.231 | 0.784 | 0.696 | 0.706 | 0.456 | 0.456 | 0.334 |
| interview_score | val | 0.165 | 0.134 | 0.966 | 0.658 | 0.676 | 0.707 | 0.451 | 0.454 | 0.389 |
| interview_score | test | 0.226 | 0.196 | 0.853 | 0.597 | 0.741 | 0.729 | 0.473 | 0.489 | 0.416 |

## `preds_v3_nopm.csv`

### `pred_composite`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| confidence_score | train_oof | 1394 | 231 | 0.387 | [0.32, 0.45] | 0.430 | 0.231 | 0.345 | 0.131 | 0.595 |
| confidence_score | val | 319 | 49 | 0.399 | [0.26, 0.51] | 0.400 | 0.262 | 0.320 | 0.134 | 0.655 |
| confidence_score | test | 298 | 51 | 0.478 | [0.34, 0.59] | 0.467 | 0.264 | 0.434 | 0.190 | 0.727 |
| speaking_skills | train_oof | 1394 | 231 | 0.359 | [0.30, 0.42] | 0.406 | 0.182 | 0.357 | 0.105 | 0.584 |
| speaking_skills | val | 319 | 49 | 0.376 | [0.27, 0.50] | 0.455 | 0.224 | 0.326 | 0.106 | 0.619 |
| speaking_skills | test | 298 | 51 | 0.396 | [0.27, 0.51] | 0.398 | 0.166 | 0.403 | 0.199 | 0.632 |
| answer_score | train_oof | 1394 | 231 | 0.390 | [0.33, 0.45] | 0.432 | 0.170 | 0.425 | 0.115 | 0.604 |
| answer_score | val | 319 | 49 | 0.367 | [0.24, 0.48] | 0.398 | 0.172 | 0.370 | 0.118 | 0.619 |
| answer_score | test | 298 | 51 | 0.432 | [0.26, 0.60] | 0.411 | 0.171 | 0.452 | 0.157 | 0.697 |
| facial_expression | train_oof | 1394 | 231 | 0.367 | [0.30, 0.43] | 0.391 | 0.200 | 0.349 | 0.088 | 0.598 |
| facial_expression | val | 319 | 49 | 0.385 | [0.26, 0.49] | 0.393 | 0.201 | 0.367 | 0.130 | 0.623 |
| facial_expression | test | 298 | 51 | 0.407 | [0.26, 0.54] | 0.405 | 0.165 | 0.420 | 0.131 | 0.716 |
| overall_performance | train_oof | 1394 | 231 | 0.384 | [0.32, 0.45] | 0.439 | 0.193 | 0.387 | 0.146 | 0.591 |
| overall_performance | val | 319 | 49 | 0.403 | [0.27, 0.53] | 0.458 | 0.196 | 0.403 | 0.171 | 0.666 |
| overall_performance | test | 298 | 51 | 0.445 | [0.28, 0.58] | 0.460 | 0.172 | 0.471 | 0.107 | 0.721 |
| extraversion | train_oof | 1394 | 231 | 0.358 | [0.29, 0.43] | 0.386 | 0.211 | 0.320 | 0.133 | 0.549 |
| extraversion | val | 319 | 49 | 0.357 | [0.27, 0.46] | 0.418 | 0.248 | 0.268 | 0.161 | 0.523 |
| extraversion | test | 298 | 51 | 0.385 | [0.24, 0.51] | 0.415 | 0.171 | 0.383 | 0.137 | 0.657 |
| interview_score | train_oof | 1394 | 231 | 0.351 | [0.29, 0.41] | 0.412 | 0.153 | 0.379 | 0.101 | 0.568 |
| interview_score | val | 319 | 49 | 0.405 | [0.30, 0.50] | 0.402 | 0.227 | 0.370 | 0.174 | 0.681 |
| interview_score | test | 298 | 51 | 0.471 | [0.33, 0.60] | 0.459 | 0.231 | 0.455 | 0.180 | 0.688 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| confidence_score | train_oof | 0.150 | 0.119 | 1.036 | 0.697 | 0.718 | 0.715 | 0.471 | 0.471 | 0.334 |
| confidence_score | val | 0.159 | 0.102 | 0.943 | 0.635 | 0.690 | 0.671 | 0.495 | 0.505 | 0.408 |
| confidence_score | test | 0.227 | 0.188 | 0.798 | 0.584 | 0.774 | 0.705 | 0.473 | 0.489 | 0.383 |
| speaking_skills | train_oof | 0.129 | 0.128 | 1.225 | 0.782 | 0.712 | 0.700 | 0.465 | 0.465 | 0.334 |
| speaking_skills | val | 0.139 | 0.105 | 1.083 | 0.687 | 0.720 | 0.743 | 0.470 | 0.482 | 0.389 |
| speaking_skills | test | 0.155 | 0.162 | 1.122 | 0.698 | 0.701 | 0.693 | 0.440 | 0.460 | 0.433 |
| answer_score | train_oof | 0.152 | 0.180 | 1.137 | 0.740 | 0.714 | 0.709 | 0.468 | 0.468 | 0.334 |
| answer_score | val | 0.125 | 0.130 | 1.010 | 0.663 | 0.704 | 0.690 | 0.502 | 0.507 | 0.379 |
| answer_score | test | 0.186 | 0.190 | 0.876 | 0.647 | 0.715 | 0.708 | 0.480 | 0.485 | 0.362 |
| facial_expression | train_oof | 0.135 | 0.122 | 1.109 | 0.731 | 0.700 | 0.692 | 0.473 | 0.473 | 0.334 |
| facial_expression | val | 0.145 | 0.134 | 0.965 | 0.670 | 0.689 | 0.686 | 0.464 | 0.462 | 0.357 |
| facial_expression | test | 0.161 | 0.172 | 0.969 | 0.668 | 0.724 | 0.677 | 0.440 | 0.445 | 0.356 |
| overall_performance | train_oof | 0.147 | 0.149 | 1.152 | 0.754 | 0.723 | 0.715 | 0.481 | 0.481 | 0.334 |
| overall_performance | val | 0.162 | 0.161 | 1.038 | 0.654 | 0.705 | 0.771 | 0.502 | 0.509 | 0.382 |
| overall_performance | test | 0.198 | 0.221 | 0.925 | 0.634 | 0.732 | 0.736 | 0.483 | 0.490 | 0.369 |
| extraversion | train_oof | 0.128 | 0.103 | 1.052 | 0.704 | 0.697 | 0.694 | 0.456 | 0.455 | 0.334 |
| extraversion | val | 0.127 | 0.068 | 0.957 | 0.604 | 0.703 | 0.696 | 0.502 | 0.507 | 0.376 |
| extraversion | test | 0.148 | 0.146 | 0.954 | 0.614 | 0.715 | 0.697 | 0.487 | 0.492 | 0.369 |
| interview_score | train_oof | 0.123 | 0.144 | 1.230 | 0.777 | 0.705 | 0.715 | 0.471 | 0.471 | 0.334 |
| interview_score | val | 0.164 | 0.134 | 0.966 | 0.661 | 0.678 | 0.703 | 0.461 | 0.468 | 0.389 |
| interview_score | test | 0.219 | 0.196 | 0.857 | 0.594 | 0.757 | 0.714 | 0.493 | 0.511 | 0.416 |

### `pred_confidence_score`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| confidence_score | train_oof | 1394 | 231 | 0.380 | [0.31, 0.44] | 0.415 | 0.231 | 0.345 | 0.119 | 0.590 |
| confidence_score | val | 319 | 49 | 0.362 | [0.21, 0.47] | 0.365 | 0.215 | 0.320 | 0.119 | 0.605 |
| confidence_score | test | 298 | 51 | 0.480 | [0.32, 0.59] | 0.482 | 0.273 | 0.434 | 0.192 | 0.728 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| confidence_score | train_oof | 0.144 | 0.119 | 1.039 | 0.704 | 0.713 | 0.700 | 0.478 | 0.478 | 0.334 |
| confidence_score | val | 0.131 | 0.102 | 0.959 | 0.648 | 0.669 | 0.646 | 0.480 | 0.477 | 0.408 |
| confidence_score | test | 0.228 | 0.188 | 0.797 | 0.580 | 0.783 | 0.711 | 0.490 | 0.507 | 0.383 |

### `pred_speaking_skills`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| speaking_skills | train_oof | 1394 | 231 | 0.345 | [0.28, 0.41] | 0.391 | 0.159 | 0.357 | 0.100 | 0.571 |
| speaking_skills | val | 319 | 49 | 0.363 | [0.25, 0.49] | 0.453 | 0.208 | 0.326 | 0.084 | 0.606 |
| speaking_skills | test | 298 | 51 | 0.399 | [0.27, 0.50] | 0.405 | 0.166 | 0.403 | 0.187 | 0.644 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| speaking_skills | train_oof | 0.119 | 0.128 | 1.232 | 0.784 | 0.709 | 0.693 | 0.457 | 0.457 | 0.334 |
| speaking_skills | val | 0.129 | 0.105 | 1.089 | 0.693 | 0.721 | 0.743 | 0.464 | 0.475 | 0.389 |
| speaking_skills | test | 0.156 | 0.162 | 1.122 | 0.688 | 0.709 | 0.695 | 0.470 | 0.487 | 0.433 |

### `pred_answer_score`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| answer_score | train_oof | 1394 | 231 | 0.407 | [0.34, 0.47] | 0.443 | 0.177 | 0.425 | 0.131 | 0.627 |
| answer_score | val | 319 | 49 | 0.350 | [0.23, 0.46] | 0.394 | 0.127 | 0.370 | 0.109 | 0.595 |
| answer_score | test | 298 | 51 | 0.431 | [0.24, 0.59] | 0.403 | 0.135 | 0.452 | 0.174 | 0.685 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| answer_score | train_oof | 0.166 | 0.180 | 1.128 | 0.740 | 0.715 | 0.720 | 0.473 | 0.473 | 0.334 |
| answer_score | val | 0.107 | 0.130 | 1.021 | 0.674 | 0.707 | 0.698 | 0.458 | 0.463 | 0.379 |
| answer_score | test | 0.183 | 0.190 | 0.877 | 0.653 | 0.713 | 0.702 | 0.460 | 0.461 | 0.362 |

### `pred_facial_expression`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| facial_expression | train_oof | 1394 | 231 | 0.362 | [0.30, 0.43] | 0.384 | 0.193 | 0.349 | 0.076 | 0.597 |
| facial_expression | val | 319 | 49 | 0.371 | [0.26, 0.47] | 0.380 | 0.199 | 0.367 | 0.094 | 0.609 |
| facial_expression | test | 298 | 51 | 0.395 | [0.25, 0.53] | 0.388 | 0.157 | 0.420 | 0.112 | 0.702 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| facial_expression | train_oof | 0.131 | 0.122 | 1.111 | 0.731 | 0.694 | 0.690 | 0.468 | 0.468 | 0.334 |
| facial_expression | val | 0.134 | 0.134 | 0.972 | 0.681 | 0.683 | 0.673 | 0.467 | 0.464 | 0.357 |
| facial_expression | test | 0.153 | 0.172 | 0.974 | 0.671 | 0.705 | 0.668 | 0.433 | 0.438 | 0.356 |

### `pred_overall_performance`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| overall_performance | train_oof | 1394 | 231 | 0.401 | [0.33, 0.46] | 0.454 | 0.197 | 0.387 | 0.154 | 0.623 |
| overall_performance | val | 319 | 49 | 0.400 | [0.28, 0.52] | 0.453 | 0.165 | 0.403 | 0.169 | 0.662 |
| overall_performance | test | 298 | 51 | 0.449 | [0.28, 0.57] | 0.478 | 0.158 | 0.471 | 0.122 | 0.717 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| overall_performance | train_oof | 0.161 | 0.149 | 1.143 | 0.750 | 0.730 | 0.722 | 0.483 | 0.483 | 0.334 |
| overall_performance | val | 0.157 | 0.161 | 1.041 | 0.656 | 0.694 | 0.770 | 0.517 | 0.518 | 0.382 |
| overall_performance | test | 0.201 | 0.221 | 0.923 | 0.629 | 0.740 | 0.749 | 0.510 | 0.513 | 0.369 |

### `pred_extraversion`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| extraversion | train_oof | 1394 | 231 | 0.349 | [0.28, 0.42] | 0.378 | 0.215 | 0.320 | 0.126 | 0.544 |
| extraversion | val | 319 | 49 | 0.337 | [0.23, 0.43] | 0.405 | 0.229 | 0.268 | 0.148 | 0.493 |
| extraversion | test | 298 | 51 | 0.381 | [0.22, 0.50] | 0.406 | 0.186 | 0.383 | 0.148 | 0.633 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| extraversion | train_oof | 0.122 | 0.103 | 1.056 | 0.706 | 0.695 | 0.689 | 0.473 | 0.473 | 0.334 |
| extraversion | val | 0.114 | 0.068 | 0.965 | 0.611 | 0.696 | 0.686 | 0.473 | 0.478 | 0.376 |
| extraversion | test | 0.143 | 0.146 | 0.956 | 0.625 | 0.703 | 0.685 | 0.463 | 0.469 | 0.369 |

### `pred_interview_score`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| interview_score | train_oof | 1394 | 231 | 0.347 | [0.29, 0.41] | 0.406 | 0.140 | 0.379 | 0.093 | 0.569 |
| interview_score | val | 319 | 49 | 0.407 | [0.30, 0.51] | 0.416 | 0.229 | 0.370 | 0.168 | 0.685 |
| interview_score | test | 298 | 51 | 0.464 | [0.30, 0.61] | 0.446 | 0.218 | 0.455 | 0.184 | 0.678 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| interview_score | train_oof | 0.120 | 0.144 | 1.232 | 0.779 | 0.702 | 0.708 | 0.469 | 0.469 | 0.334 |
| interview_score | val | 0.165 | 0.134 | 0.965 | 0.656 | 0.690 | 0.710 | 0.464 | 0.470 | 0.389 |
| interview_score | test | 0.214 | 0.196 | 0.860 | 0.601 | 0.735 | 0.717 | 0.487 | 0.504 | 0.416 |
