"""
make_fusion_preds.py  -  the final VIDEO-branch predictions in one file, ready for text/audio/video fusion.

    python make_fusion_preds.py
    -> results_final/video_predictions.csv   (+ .parquet if pyarrow is installed)

Final video model = average of two different model families (test results were seen while designing it):
  A. v3 feature ensemble + 5 fps MediaPipe summary features   results_v3/preds_v3_pm_mpadd.csv
     (python build_features_mp.py; python train_v3.py --mp add)
  B. temporal ensemble (TCN + BiGRU + Transformer) on 5 fps MediaPipe sequences
     results_temporal_mp/preds_temporal_ensemble.csv  (python train_temporal.py --seq sequences_recruitview_mp.npz --tag mp)
Each is z-scored with TRAIN-row stats, averaged, then mapped to the label scale with a linear fit on TRAIN rows
(so RMSE / CCC are meaningful). Train rows are predicted by models not fitted on that person (GroupKFold by user_no),
BUT the temporal models (B) choose their best epoch on the same fold they predict, so train rows may be optimistic.
val / test people are not used for fitting or early stopping.

Columns: id (int, = number in vid_XXXX), video_id ("0001"), file_name, user_no, split (train/val/test),
  pred_<target>        final prediction on the label scale       <- use this for fusion
  pred_composite       final prediction of the 7-label composite (z units)
  v3mp_<target>, temporal_<target>   the two components (z units), for stacking experiments
  len_only_<target>    log-length-only prediction (label scale): the baseline any branch must beat
  log_duration         log(1 + seconds)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_final"
TARGETS = ["confidence_score", "speaking_skills", "answer_score", "facial_expression",
           "overall_performance", "extraversion", "interview_score"]
A = ROOT / "results_v3" / "preds_v3_pm_mpadd.csv"
B = ROOT / "results_temporal_mp" / "preds_temporal_ensemble.csv"


def z(x, tr):
    return (x - x[tr].mean()) / x[tr].std()


def calib(p, y, tr):
    ok = tr & np.isfinite(y)
    a, b = np.polyfit(p[ok], y[ok], 1)
    return a * p + b


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from evaluate_metrics import load_meta
    meta = load_meta()
    a = pd.read_csv(A).set_index("id")
    b = pd.read_csv(B).set_index("id")
    df = meta[["id", "file_name", "user_no", "split", "log_dur"] + TARGETS].copy()
    df["split"] = df.split.replace({"train_oof": "train"})
    df = df.set_index("id")
    tr = (df.split == "train").to_numpy()
    out = pd.DataFrame(index=df.index)
    out["video_id"] = [f"{i:04d}" for i in df.index]
    out["file_name"], out["user_no"], out["split"] = df.file_name, df.user_no, df.split
    out["log_duration"] = df.log_dur
    for t in TARGETS:
        za = z(a.loc[df.index, f"pred_{t}"].to_numpy(), tr)
        zb = z(b.loc[df.index, f"pred_{t}"].to_numpy(), tr)
        avg = (za + zb) / 2
        y = df[t].to_numpy(float)
        out[f"pred_{t}"] = calib(avg, y, tr)
        out[f"v3mp_{t}"], out[f"temporal_{t}"] = za, zb
        out[f"len_only_{t}"] = calib(-df.log_dur.to_numpy(), y, tr)
    za = z(a.loc[df.index, "pred_composite"].to_numpy(), tr)
    zb = z(b.loc[df.index, "pred_composite"].to_numpy(), tr)
    out["pred_composite"] = (za + zb) / 2          # each branch counted once
    out = out.reset_index()
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "video_predictions.csv", index=False)
    try:
        out.to_parquet(OUT / "video_predictions.parquet", index=False)
    except Exception:  # noqa: BLE001  (pyarrow not installed)
        pass
    print(f"{len(out)} rows -> {OUT / 'video_predictions.csv'}  (split counts: {out.split.value_counts().to_dict()})")


if __name__ == "__main__":
    main()
