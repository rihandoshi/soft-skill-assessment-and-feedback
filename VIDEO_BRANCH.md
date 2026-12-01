# Video branch (RecruitView, team split)

All numbers use the team split by `user_no` (`RecruitView2/Split Dataset/{train,val,test}_users.txt`, seed 21:
231 / 49 / 51 users, 1394 / 319 / 298 answers). Models were compared on **val** and **test**: test results were
seen while the final model was being designed, so the test numbers are not a fully untouched estimate.
Train rows are predicted by models not fitted on that person, with the caveat on early stopping below.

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
extraversion, interview_score. There are no missing rows. Four videos with a face in under 50% of frames
(`vid_0178`, `vid_0429`, `vid_0454`, `vid_0476`) still get a prediction, but it is unreliable.

**Warning for stacking:** the temporal models choose their best epoch on the same fold they then predict, so the
train-row `temporal_<target>` and `pred_<target>` values may be optimistic, by an amount we have not measured.
Weights or stackers fitted on train rows may over-trust the video branch. `v3mp_<target>` has no early stopping on
the predicted fold, but its person-mean features use a person's other answers (no labels). Our folds also differ from `fuse.py`.
Val and test people were not used for fitting or early stopping.

Regenerate with `python make_fusion_preds.py`. The full metrics report is in `results_final/evaluation_report.md`.

## Correction (2 December 2026)

`pred_composite` in commit `4dbb611` counted the v3 branch twice. It is fixed here; the `pred_<target>` columns are unchanged.
Several claims in the earlier version of this file were too strong and have been corrected.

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

Mean over the 7 labels on test: final r 0.471 against 0.431 for length alone; beyond-length 0.226.
Per-label test r is 0.42–0.52 (`results_final/evaluation_report.md`).

How sure we are (composite, 95% CI resampling people):
- Beyond-length on test: 0.288 [0.156, 0.407], clearly above zero.
- Plain r over length alone: val +0.107 [+0.024, +0.188], test +0.048 [-0.013, +0.122].
- Beyond-length, final minus v3: val +0.056 [+0.006, +0.102], test +0.017 [-0.034, +0.073].
- Beyond-length, final minus v3 + MediaPipe: val +0.038 [+0.003, +0.069], test -0.004 [-0.039, +0.031].
- The 5 fps GRU alone has higher val beyond-length (0.361), so the average is not the best on every measure.

What we learned:
- Adding 5 fps MediaPipe channels raises beyond-length in both model families, but not every gain is outside noise.
  Frame rate, gaze and pose were not tested separately.
- We found no sign that the temporal models use order: shuffling frames barely changes test beyond-length
  (0.187 to 0.184) and attention is almost uniform. Motion channels are computed before shuffling, so this is not proof. They are kept for the explainability layer
  (`predict_temporal.py` gives per-moment attention and per-group occlusion), and because averaging two
  different model families helps.
- Feature-group importance (beyond-length lost when hidden) is unstable between val and test. Posture is the only
  group in the top three on both. Hiding gaze or mouth improves test. Wrists are visible in under 2% of frames.
- `group_contribution` in `predict_temporal.py` is the change in the prediction, not accuracy lost.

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

## Score one new video (demo)

```
python predict_video.py answer.mp4 --out answer.json
```

In a server, load once and reuse: `from predict_video import VideoScorer; s = VideoScorer(); s.predict("answer.webm")`.
Wrap `predict` in try/except: it raises `ValueError` for no face or an unreadable file. Non-mp4 recordings are converted first.

- Use the versions in `requirements-demo.txt`, with MediaPipe installed as noted there. scikit-learn must be 1.9.1.
- **One answer:** the person-mean features are set to the answer's own features. Val, mean of 7 labels, r / beyond-length:
  own features 0.425 / 0.260, no-person-mean model 0.422 / 0.255, train median 0.422 / 0.253. Differences between the
  last three are within noise. With all of a person's answers the batch model gets 0.435 / 0.279.
- **Versions:** the saved models were refitted with scikit-learn 1.9.1. Gradient boosting differs from the published
  run (1.6.1), so batch label predictions differ by up to 0.07. Ridge, SVR and the temporal models are the same.
- **Explanation:** it covers the temporal branch only. Attention was almost uniform on every video tested, so show top
  moments only if `top_moments_informative` is true. `group_contribution` is a change in prediction, not a reason.
- Scores are human impressions and depend strongly on answer length. Show `warnings`. Not for real hiring decisions.
- Rebuild the files with `python save_video_models.py`. The SVR files contain training feature rows.
