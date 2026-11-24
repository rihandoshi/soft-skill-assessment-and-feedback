# Video branch (RecruitView, team split)

All numbers use the team split by `user_no` (`RecruitView2/Split Dataset/{train,val,test}_users.txt`, seed 21:
231 / 49 / 51 users, 1394 / 319 / 298 answers). Models are chosen on **val** and reported on **test**.
Train-row predictions are out-of-fold (GroupKFold by `user_no` inside train).

## For fusion: use `results_final/video_predictions.csv`

One row per RecruitView answer (all 2011), keyed by `id` (int, the number in `vid_XXXX.mp4`) and
`video_id` (`"0001"`, the same format as `fusion/run_video_branch.py`).

| column | meaning |
|---|---|
| `split` | train / val / test |
| `pred_<target>` | **final video prediction on the label scale**: use this |
| `pred_composite` | prediction of the 7-label composite (z units) |
| `v3mp_<target>`, `temporal_<target>` | the two components (z units), for stacking experiments |
| `len_only_<target>` | log-length-only prediction: the baseline every branch must beat |
| `log_duration` | log(1 + seconds) |

Targets: confidence_score, speaking_skills, answer_score, facial_expression, overall_performance,
extraversion, interview_score. There are no missing rows: videos with poor face detection still get a prediction.

Note for stacking: our train OOF folds are GroupKFold(5) by user, not the same folds as `fuse.py`.
Each train prediction is still out-of-fold for its own person, so stacking on them does not leak labels.

Regenerate with `python make_fusion_preds.py`. The full metrics report is in `results_final/evaluation_report.md`.

## Final model

The final model is the average of two model families, each z-scored on train and then mapped to the label
scale with a linear fit on train:

1. **v3 + MediaPipe features**: Ridge + gradient boosting + SVR on Py-Feat aggregates, blendshapes,
   framing, log length and 5 fps MediaPipe summary statistics (gaze, posture, blinks, motion).
2. **Temporal ensemble**: TCN + BiGRU + Transformer on the 5 fps MediaPipe + Py-Feat sequences
   (5 folds × 3 seeds × 3 architectures = 45 checkpoints, in `models_temporal_mp/`).

## Results: composite of the 7 labels

"Beyond length" is the partial Pearson after controlling for log video length. Length alone gets test
r 0.52 on the composite and 0.38–0.47 on single labels, so beyond-length is the honest measure of what the
video adds.

| model | val r | test r | val beyond length | test beyond length |
|---|---|---|---|---|
| video length only | 0.42 | 0.52 | 0 | 0 |
| v3 (Py-Feat features) | 0.48 | 0.53 | 0.30 | 0.27 |
| v3 + MediaPipe features | 0.49 | 0.54 | 0.31 | 0.29 |
| temporal 1 Hz | 0.49 | 0.54 | 0.28 | 0.20 |
| temporal 5 fps MediaPipe | 0.52 | 0.55 | 0.35 | 0.23 |
| **final: average of the two** | **0.53** | **0.56** | **0.35** | **0.29** |

Per-label test Pearson for the final model: 0.42–0.52 (`results_final/evaluation_report.md`).

What we learned:
- The 5 fps MediaPipe channels (iris gaze, posture, motion) help both model families.
- The temporal models do **not** use temporal order: shuffling the frames changes nothing and attention is
  almost uniform. They work like a learned average. They are kept for the explainability layer
  (`predict_temporal.py` gives per-moment attention and per-group occlusion), and because averaging two
  different model families helps.
- Feature groups by importance (occlusion): action units, posture, head pose, mouth, framing, motion, gaze.
  Hands have almost no effect, because they are rarely in frame.

## Reproduce from the videos

```
pip install -r requirements-video.txt        # plus torch with CUDA for the temporal model
pip install --no-deps mediapipe==1.2.3; pip install absl-py flatbuffers sounddevice
python extract_features_recruitview.py       # Py-Feat 1 Hz frame cache (slow; already done for features_recruitview.csv)
python build_features_v3.py                  # -> features_recruitview_v3.csv (committed)
python extract_mediapipe.py                  # 5 fps MediaPipe face + pose, ~25 min on 16 CPU workers
python build_features_mp.py                  # -> features_recruitview_mp.csv (committed)
python train_v3.py --mp add                  # -> results_v3/preds_v3_pm_mpadd.csv, ~10 min
python build_sequences_mp.py                 # -> sequences_recruitview_mp.npz (113 MB, not committed)
python train_temporal.py --seq sequences_recruitview_mp.npz --tag mp    # ~45 min on an RTX 4070 laptop
python make_fusion_preds.py                  # -> results_final/video_predictions.csv
python evaluate_metrics.py --preds results_final/video_predictions.csv --out results_final/evaluation_report.md
```

The committed feature CSVs let you rerun `train_v3.py` without the videos. The frame caches and `.npz`
sequence files are not committed because of their size.

MediaPipe models (Apache-2.0, committed in `models_mediapipe/`):
- https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
- https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task

## Explanations

```
python predict_temporal.py --tag mp --split test      # needs sequences_recruitview_mp.npz
```

This writes JSON per video containing the score, the length part, the visual part, attention over time, the
top moments and each group's contribution.
