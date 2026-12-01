# Evaluation report

Generated 2026-12-02 01:11 by `evaluate_metrics.py`.

Predictions: `video_predictions.csv`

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
| answer_score | video_predictions / pred_composite | 0.435 | 0.484 | [0.28, 0.65] | 0.459 | 0.222 | 0.452 | 0.171 |
| confidence_score | video_predictions / pred_composite | 0.436 | 0.505 | [0.35, 0.61] | 0.493 | 0.288 | 0.434 | 0.215 |
| extraversion | video_predictions / pred_extraversion | 0.387 | 0.426 | [0.28, 0.54] | 0.431 | 0.221 | 0.383 | 0.161 |
| facial_expression | video_predictions / pred_facial_expression | 0.456 | 0.442 | [0.30, 0.56] | 0.426 | 0.191 | 0.420 | 0.142 |
| interview_score | video_predictions / pred_interview_score | 0.455 | 0.517 | [0.38, 0.63] | 0.496 | 0.284 | 0.455 | 0.176 |
| overall_performance | video_predictions / pred_overall_performance | 0.463 | 0.497 | [0.31, 0.63] | 0.493 | 0.211 | 0.471 | 0.136 |
| speaking_skills | video_predictions / pred_speaking_skills | 0.436 | 0.424 | [0.29, 0.54] | 0.444 | 0.176 | 0.403 | 0.199 |

The choice is made on VAL only, so picking a column does not use TEST. This does not cover TEST results seen earlier while designing the models.

## `video_predictions.csv`

### `pred_confidence_score`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| confidence_score | train_oof | 1394 | 231 | 0.424 | [0.36, 0.49] | 0.458 | 0.265 | 0.345 | 0.140 | 0.642 |
| confidence_score | val | 319 | 49 | 0.424 | [0.28, 0.53] | 0.409 | 0.294 | 0.320 | 0.161 | 0.681 |
| confidence_score | test | 298 | 51 | 0.505 | [0.36, 0.62] | 0.497 | 0.291 | 0.434 | 0.211 | 0.747 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| confidence_score | train_oof | 0.180 | 0.119 | 1.018 | 0.689 | 0.733 | 0.727 | 0.476 | 0.476 | 0.334 |
| confidence_score | val | 0.179 | 0.102 | 0.931 | 0.638 | 0.691 | 0.678 | 0.467 | 0.482 | 0.408 |
| confidence_score | test | 0.254 | 0.188 | 0.784 | 0.576 | 0.788 | 0.723 | 0.480 | 0.497 | 0.383 |

### `pred_speaking_skills`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| speaking_skills | train_oof | 1394 | 231 | 0.403 | [0.35, 0.46] | 0.447 | 0.209 | 0.357 | 0.133 | 0.642 |
| speaking_skills | val | 319 | 49 | 0.436 | [0.34, 0.54] | 0.521 | 0.307 | 0.326 | 0.134 | 0.693 |
| speaking_skills | test | 298 | 51 | 0.424 | [0.29, 0.54] | 0.444 | 0.176 | 0.403 | 0.199 | 0.684 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| speaking_skills | train_oof | 0.162 | 0.128 | 1.201 | 0.764 | 0.734 | 0.720 | 0.478 | 0.478 | 0.334 |
| speaking_skills | val | 0.185 | 0.105 | 1.054 | 0.667 | 0.746 | 0.792 | 0.511 | 0.521 | 0.389 |
| speaking_skills | test | 0.180 | 0.162 | 1.106 | 0.694 | 0.712 | 0.726 | 0.446 | 0.470 | 0.433 |

### `pred_answer_score`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| answer_score | train_oof | 1394 | 231 | 0.468 | [0.41, 0.53] | 0.496 | 0.230 | 0.425 | 0.163 | 0.704 |
| answer_score | val | 319 | 49 | 0.428 | [0.32, 0.53] | 0.464 | 0.233 | 0.370 | 0.154 | 0.689 |
| answer_score | test | 298 | 51 | 0.485 | [0.30, 0.64] | 0.458 | 0.211 | 0.452 | 0.178 | 0.756 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| answer_score | train_oof | 0.219 | 0.180 | 1.091 | 0.720 | 0.747 | 0.743 | 0.501 | 0.501 | 0.334 |
| answer_score | val | 0.172 | 0.130 | 0.983 | 0.653 | 0.720 | 0.739 | 0.492 | 0.501 | 0.379 |
| answer_score | test | 0.223 | 0.190 | 0.855 | 0.621 | 0.735 | 0.736 | 0.523 | 0.526 | 0.362 |

### `pred_facial_expression`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| facial_expression | train_oof | 1394 | 231 | 0.417 | [0.35, 0.48] | 0.427 | 0.246 | 0.349 | 0.109 | 0.669 |
| facial_expression | val | 319 | 49 | 0.456 | [0.33, 0.55] | 0.463 | 0.294 | 0.367 | 0.181 | 0.700 |
| facial_expression | test | 298 | 51 | 0.442 | [0.30, 0.56] | 0.426 | 0.191 | 0.420 | 0.142 | 0.749 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| facial_expression | train_oof | 0.174 | 0.122 | 1.084 | 0.714 | 0.716 | 0.711 | 0.488 | 0.488 | 0.334 |
| facial_expression | val | 0.204 | 0.134 | 0.931 | 0.644 | 0.715 | 0.710 | 0.486 | 0.483 | 0.357 |
| facial_expression | test | 0.190 | 0.172 | 0.952 | 0.663 | 0.723 | 0.684 | 0.463 | 0.468 | 0.356 |

### `pred_overall_performance`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| overall_performance | train_oof | 1394 | 231 | 0.434 | [0.38, 0.49] | 0.483 | 0.220 | 0.387 | 0.167 | 0.663 |
| overall_performance | val | 319 | 49 | 0.463 | [0.35, 0.57] | 0.526 | 0.251 | 0.403 | 0.195 | 0.749 |
| overall_performance | test | 298 | 51 | 0.497 | [0.31, 0.63] | 0.493 | 0.211 | 0.471 | 0.136 | 0.762 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| overall_performance | train_oof | 0.188 | 0.149 | 1.124 | 0.737 | 0.750 | 0.731 | 0.505 | 0.505 | 0.334 |
| overall_performance | val | 0.211 | 0.161 | 1.007 | 0.631 | 0.733 | 0.804 | 0.542 | 0.548 | 0.382 |
| overall_performance | test | 0.247 | 0.221 | 0.896 | 0.615 | 0.743 | 0.761 | 0.507 | 0.512 | 0.369 |

### `pred_extraversion`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| extraversion | train_oof | 1394 | 231 | 0.409 | [0.35, 0.47] | 0.430 | 0.271 | 0.320 | 0.155 | 0.615 |
| extraversion | val | 319 | 49 | 0.387 | [0.28, 0.51] | 0.443 | 0.290 | 0.268 | 0.216 | 0.547 |
| extraversion | test | 298 | 51 | 0.426 | [0.28, 0.54] | 0.431 | 0.221 | 0.383 | 0.161 | 0.704 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| extraversion | train_oof | 0.167 | 0.103 | 1.028 | 0.689 | 0.717 | 0.712 | 0.474 | 0.474 | 0.334 |
| extraversion | val | 0.150 | 0.068 | 0.945 | 0.595 | 0.709 | 0.713 | 0.470 | 0.477 | 0.376 |
| extraversion | test | 0.180 | 0.146 | 0.936 | 0.615 | 0.707 | 0.705 | 0.483 | 0.488 | 0.369 |

### `pred_interview_score`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| interview_score | train_oof | 1394 | 231 | 0.427 | [0.37, 0.48] | 0.479 | 0.221 | 0.379 | 0.143 | 0.676 |
| interview_score | val | 319 | 49 | 0.455 | [0.35, 0.53] | 0.453 | 0.285 | 0.370 | 0.199 | 0.748 |
| interview_score | test | 298 | 51 | 0.517 | [0.38, 0.63] | 0.496 | 0.284 | 0.455 | 0.176 | 0.745 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| interview_score | train_oof | 0.182 | 0.144 | 1.188 | 0.754 | 0.742 | 0.746 | 0.503 | 0.503 | 0.334 |
| interview_score | val | 0.207 | 0.134 | 0.941 | 0.640 | 0.689 | 0.749 | 0.495 | 0.503 | 0.389 |
| interview_score | test | 0.263 | 0.196 | 0.832 | 0.588 | 0.759 | 0.746 | 0.483 | 0.506 | 0.416 |

### `pred_composite`

**Correlation**

| target | split | n | people | Pearson | 95% CI | Spearman | beyond length | length only | within person | person level |
|---|---|---|---|---|---|---|---|---|---|---|
| confidence_score | train_oof | 1394 | 231 | 0.431 | [0.36, 0.49] | 0.460 | 0.275 | 0.345 | 0.156 | 0.650 |
| confidence_score | val | 319 | 49 | 0.436 | [0.30, 0.54] | 0.422 | 0.315 | 0.320 | 0.173 | 0.689 |
| confidence_score | test | 298 | 51 | 0.505 | [0.35, 0.61] | 0.493 | 0.288 | 0.434 | 0.215 | 0.746 |
| speaking_skills | train_oof | 1394 | 231 | 0.414 | [0.36, 0.47] | 0.455 | 0.230 | 0.357 | 0.139 | 0.658 |
| speaking_skills | val | 319 | 49 | 0.431 | [0.34, 0.54] | 0.512 | 0.298 | 0.326 | 0.121 | 0.690 |
| speaking_skills | test | 298 | 51 | 0.425 | [0.29, 0.53] | 0.436 | 0.181 | 0.403 | 0.204 | 0.682 |
| answer_score | train_oof | 1394 | 231 | 0.463 | [0.40, 0.52] | 0.491 | 0.228 | 0.425 | 0.161 | 0.697 |
| answer_score | val | 319 | 49 | 0.435 | [0.32, 0.52] | 0.466 | 0.251 | 0.370 | 0.155 | 0.701 |
| answer_score | test | 298 | 51 | 0.484 | [0.28, 0.65] | 0.459 | 0.222 | 0.452 | 0.171 | 0.758 |
| facial_expression | train_oof | 1394 | 231 | 0.424 | [0.36, 0.48] | 0.434 | 0.257 | 0.349 | 0.113 | 0.677 |
| facial_expression | val | 319 | 49 | 0.453 | [0.33, 0.56] | 0.459 | 0.286 | 0.367 | 0.176 | 0.697 |
| facial_expression | test | 298 | 51 | 0.449 | [0.31, 0.57] | 0.442 | 0.201 | 0.420 | 0.143 | 0.764 |
| overall_performance | train_oof | 1394 | 231 | 0.441 | [0.39, 0.50] | 0.494 | 0.239 | 0.387 | 0.171 | 0.673 |
| overall_performance | val | 319 | 49 | 0.460 | [0.35, 0.59] | 0.532 | 0.253 | 0.403 | 0.194 | 0.743 |
| overall_performance | test | 298 | 51 | 0.497 | [0.31, 0.63] | 0.491 | 0.220 | 0.471 | 0.134 | 0.762 |
| extraversion | train_oof | 1394 | 231 | 0.408 | [0.34, 0.47] | 0.423 | 0.267 | 0.320 | 0.146 | 0.623 |
| extraversion | val | 319 | 49 | 0.368 | [0.24, 0.49] | 0.423 | 0.264 | 0.268 | 0.199 | 0.518 |
| extraversion | test | 298 | 51 | 0.423 | [0.27, 0.55] | 0.427 | 0.207 | 0.383 | 0.157 | 0.703 |
| interview_score | train_oof | 1394 | 231 | 0.427 | [0.37, 0.48] | 0.477 | 0.222 | 0.379 | 0.150 | 0.671 |
| interview_score | val | 319 | 49 | 0.450 | [0.35, 0.53] | 0.442 | 0.276 | 0.370 | 0.206 | 0.734 |
| interview_score | test | 298 | 51 | 0.519 | [0.38, 0.64] | 0.500 | 0.287 | 0.455 | 0.179 | 0.746 |

**Error and classification** (calibrated on train)

| target | split | R2 | R2 len-only | RMSE | MAE | AUC low | AUC high | acc3 | bacc3 | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| confidence_score | train_oof | 0.185 | 0.119 | 1.014 | 0.688 | 0.732 | 0.726 | 0.473 | 0.473 | 0.334 |
| confidence_score | val | 0.189 | 0.102 | 0.926 | 0.635 | 0.695 | 0.689 | 0.480 | 0.490 | 0.408 |
| confidence_score | test | 0.254 | 0.188 | 0.784 | 0.577 | 0.789 | 0.720 | 0.487 | 0.500 | 0.383 |
| speaking_skills | train_oof | 0.172 | 0.128 | 1.195 | 0.762 | 0.737 | 0.724 | 0.479 | 0.479 | 0.334 |
| speaking_skills | val | 0.182 | 0.105 | 1.056 | 0.668 | 0.742 | 0.790 | 0.517 | 0.526 | 0.389 |
| speaking_skills | test | 0.180 | 0.162 | 1.106 | 0.703 | 0.711 | 0.719 | 0.443 | 0.466 | 0.433 |
| answer_score | train_oof | 0.215 | 0.180 | 1.094 | 0.722 | 0.742 | 0.739 | 0.484 | 0.484 | 0.334 |
| answer_score | val | 0.180 | 0.130 | 0.978 | 0.647 | 0.718 | 0.735 | 0.495 | 0.505 | 0.379 |
| answer_score | test | 0.223 | 0.190 | 0.855 | 0.623 | 0.739 | 0.735 | 0.523 | 0.528 | 0.362 |
| facial_expression | train_oof | 0.180 | 0.122 | 1.080 | 0.712 | 0.719 | 0.712 | 0.481 | 0.481 | 0.334 |
| facial_expression | val | 0.201 | 0.134 | 0.933 | 0.644 | 0.713 | 0.712 | 0.505 | 0.501 | 0.357 |
| facial_expression | test | 0.196 | 0.172 | 0.949 | 0.659 | 0.735 | 0.696 | 0.463 | 0.469 | 0.356 |
| overall_performance | train_oof | 0.195 | 0.149 | 1.120 | 0.733 | 0.756 | 0.735 | 0.503 | 0.503 | 0.334 |
| overall_performance | val | 0.209 | 0.161 | 1.008 | 0.630 | 0.739 | 0.806 | 0.552 | 0.559 | 0.382 |
| overall_performance | test | 0.246 | 0.221 | 0.897 | 0.621 | 0.739 | 0.758 | 0.500 | 0.507 | 0.369 |
| extraversion | train_oof | 0.167 | 0.103 | 1.029 | 0.689 | 0.714 | 0.712 | 0.467 | 0.467 | 0.334 |
| extraversion | val | 0.135 | 0.068 | 0.953 | 0.600 | 0.703 | 0.706 | 0.492 | 0.498 | 0.376 |
| extraversion | test | 0.178 | 0.146 | 0.936 | 0.614 | 0.714 | 0.702 | 0.473 | 0.480 | 0.369 |
| interview_score | train_oof | 0.182 | 0.144 | 1.188 | 0.754 | 0.741 | 0.747 | 0.498 | 0.498 | 0.334 |
| interview_score | val | 0.202 | 0.134 | 0.944 | 0.646 | 0.677 | 0.742 | 0.502 | 0.508 | 0.389 |
| interview_score | test | 0.264 | 0.196 | 0.832 | 0.584 | 0.766 | 0.747 | 0.490 | 0.513 | 0.416 |
