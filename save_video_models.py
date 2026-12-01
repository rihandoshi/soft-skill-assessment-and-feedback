"""
save_video_models.py  -  fit the v3 + MediaPipe models on TRAIN people and save them for predict_video.py.

    .venv\Scripts\python save_video_models.py                   # models_v3_pm/, used by predict_video.py
    .venv\Scripts\python save_video_models.py --variant nopm    # comparison only; needs
                                                              # train_v3.py --no-person-mean --mp add first

Gradient boosting draws its random feature subsets differently in scikit-learn 1.6.1 (which produced the published
predictions) and 1.9.1 (needed next to Py-Feat). Ridge and SVR are identical; final label-scale predictions differ
by up to 0.07. With 1.6.1 the published v3 predictions are reproduced exactly.

Run it with the environment that will load the files (pickles depend on the scikit-learn version).
Output: models_v3_<variant>/  one <target>.joblib each (Ridge, HGB, SVR pipelines incl. imputers and scalers, and the
train-prediction stats used for z-scoring) and maps.joblib:
  features   input column order
  z_v3, z_temporal   (mean, sd) of the TRAIN out-of-fold predictions of each branch, as in make_fusion_preds.py
  linear     (slope, intercept) from the averaged z-score to each label scale, fitted on TRAIN rows
"""
import argparse
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn

from train_v3 import COMPOSITE_LABELS, ROOT, TARGETS, Ensemble, add_person_mean, load, winsor

ALL = TARGETS + ["composite"]
TEMPORAL = ROOT / "results_temporal_mp" / "preds_temporal_ensemble.csv"


def stats(p, tr):
    return float(p[tr].mean()), float(p[tr].std())      # numpy sd, the same as make_fusion_preds.z


def make_maps(df, tr, v3_preds, tmp_preds):
    """z-score stats and label-scale lines, exactly as make_fusion_preds.py computes them."""
    m = dict(z_v3={}, z_temporal={}, linear={})
    for t in ALL:
        a, b = v3_preds[f"pred_{t}"].to_numpy(), tmp_preds[f"pred_{t}"].to_numpy()
        m["z_v3"][t], m["z_temporal"][t] = stats(a, tr), stats(b, tr)
        za = (a - m["z_v3"][t][0]) / m["z_v3"][t][1]
        zb = (b - m["z_temporal"][t][0]) / m["z_temporal"][t][1]
        if t != "composite":
            y = df[t].to_numpy(float)
            ok = tr & np.isfinite(y)
            m["linear"][t] = tuple(float(v) for v in np.polyfit(((za + zb) / 2)[ok], y[ok], 1))
    return m


def v3_predict(model, X):
    return np.mean([(p.predict(X) - mu) / sd for p, (mu, sd) in zip(model["pipelines"], model["stats"])], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["nopm", "pm"], default="pm")
    args = ap.parse_args()
    out = ROOT / f"models_v3_{args.variant}"
    out.mkdir(exist_ok=True)

    df, feats = load("add")
    if args.variant == "pm":
        df, feats = add_person_mean(df, feats)
    tr = (df.split == "train").to_numpy()
    mu, sd = df.loc[tr, COMPOSITE_LABELS].mean(), df.loc[tr, COMPOSITE_LABELS].std()
    df["composite"] = ((df[COMPOSITE_LABELS] - mu) / sd).mean(axis=1)
    v3 = pd.read_csv(ROOT / "results_v3" / f"preds_v3_{args.variant}_mpadd.csv").set_index("id").loc[df.id].reset_index()
    tmp = pd.read_csv(TEMPORAL).set_index("id").loc[df.id].reset_index()

    worst = 0.0
    for t in ALL:
        y = df[t].to_numpy(float)
        e = Ensemble().fit(df.loc[tr, feats], winsor(y[tr], y[tr]))
        model = dict(target=t, names=["Ridge", "HGB", "SVR"], pipelines=e.ms, stats=e.st)
        joblib.dump(model, out / f"{t}.joblib", compress=3)
        # refit must reproduce the stored val/test predictions
        gap = float(np.abs(v3_predict(model, df.loc[~tr, feats]) - v3.loc[~tr, f"pred_{t}"].to_numpy()).max())
        worst = max(worst, gap)
        print(f"  {t:20s} max difference from stored val/test predictions (z units): {gap:.2e}", flush=True)
    maps = make_maps(df, tr, v3, tmp)
    maps.update(variant=args.variant, features=list(feats), targets=TARGETS,
                duration_range=(float(df.duration_sec[tr].min()), float(df.duration_sec[tr].max())),
                versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__))
    joblib.dump(maps, out / "maps.joblib", compress=3)
    size = sum(f.stat().st_size for f in out.glob("*.joblib")) / 1e6
    print(f"saved {out.name}/ ({size:.0f} MB, {len(feats)} features); worst difference {worst:.2e}")


if __name__ == "__main__":
    main()
