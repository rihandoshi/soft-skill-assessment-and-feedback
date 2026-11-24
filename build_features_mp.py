"""
build_features_mp.py  -  per-video summary features from the 5 fps MediaPipe frames (no temporal model).

    python extract_mediapipe.py        # once: frame_features_mp/recruitview/<video>.csv (5 fps)
    python build_features_mp.py        # ~1 min -> features_recruitview_mp.csv (2011 rows)
    python train_v3.py --mp            # v3 ensemble + these features

Why: the temporal round-2 run showed the sequence models do not use temporal order (shuffling frames changed
nothing, attention was ~uniform). Their gain over the 1 Hz model came from the richer MediaPipe channels
(iris gaze, posture, 5 fps blendshapes). Summary statistics capture that at a fraction of the cost and feed
straight into the v3 ensemble.

Features per video (all rates / averages, never counts, so they do not scale with video length):
  * mean, std, p10, p90 of every continuous channel over frames with a detection
    (blendshapes, head pose, iris gaze, eye opening, framing, posture, wrists)
  * detection rates: face_ok, pose_ok, wrist visibility
  * motion energy: mean |frame-to-frame change| of head rotation, face position, shoulders (per second)
  * blink rate (per minute), gaze aversion share (|yaw| > 15 deg or |iris_gx| > 0.15), smile share
  * opening / middle / closing third means of a few interpretable channels, and closing-minus-opening
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "frame_features_mp" / "recruitview"
OUT = ROOT / "features_recruitview_mp.csv"

SKIP = {"frame", "time_sec", "face_ok", "pose_ok", "wrist_l_vis", "wrist_r_vis"}
THIRDS = ["mp_mouthSmileLeft", "mp_jawOpen", "mp_browInnerUp", "mp_yaw", "mp_pitch", "iris_gx", "iris_gy",
          "eye_open_r", "mp_face_size", "sh_width", "head_height", "ear_shoulder"]


def motion(df, cols, fps):
    v = df[cols].to_numpy(float)
    d = np.abs(np.diff(v, axis=0))
    d = d[np.isfinite(d).all(1)] if len(d) else d
    return float(d.sum(1).mean() * fps) if len(d) else np.nan


def features(path):
    df = pd.read_csv(path)
    r = {"file_name": path.stem + ".mp4", "mp_n_frames": len(df)}
    if len(df) < 2:
        return r
    dt = np.median(np.diff(df.time_sec)) or 0.2
    fps = 1.0 / dt
    face = df[df.face_ok == 1]
    pose = df[df.pose_ok == 1] if "pose_ok" in df else df.iloc[:0]
    r["face_rate"] = df.face_ok.mean()
    r["pose_rate"] = df.pose_ok.mean() if "pose_ok" in df else 0.0
    for s in ("l", "r"):
        c = f"wrist_{s}_vis"
        r[f"wrist_{s}_rate"] = df[c].mean() if c in df else 0.0
    for c in df.columns:
        if c in SKIP:
            continue
        src = pose if c.startswith(("sh_", "head_", "ear_", "wrist_")) else face
        x = src[c].to_numpy(float) if c in src else np.array([])
        x = x[np.isfinite(x)]
        if len(x) == 0:
            continue
        r[f"{c}_mean"], r[f"{c}_std"] = x.mean(), x.std()
        r[f"{c}_p10"], r[f"{c}_p90"] = np.percentile(x, [10, 90])
    if len(face) > 1:
        r["mot_head_rot"] = motion(face, ["mp_pitch", "mp_yaw", "mp_roll"], fps)
        r["mot_face_pos"] = motion(face, ["mp_face_cx", "mp_face_cy", "mp_face_size"], fps)
        blink = ((face.mp_eyeBlinkLeft + face.mp_eyeBlinkRight) / 2 > 0.5).astype(int).to_numpy()
        onsets = int(((blink[1:] == 1) & (blink[:-1] == 0)).sum())
        r["blink_per_min"] = onsets / (len(face) / fps / 60)
        r["gaze_avert_share"] = float(((face.mp_yaw.abs() > 15) | (face.iris_gx.abs() > 0.15)).mean())
        r["smile_share"] = float(((face.mp_mouthSmileLeft + face.mp_mouthSmileRight) / 2 > 0.3).mean())
    if len(pose) > 1:
        r["mot_shoulders"] = motion(pose, ["sh_cx", "sh_cy", "sh_width"], fps)
    n = len(df)
    parts = {"open": df.iloc[: n // 3], "mid": df.iloc[n // 3: 2 * n // 3], "close": df.iloc[2 * n // 3:]}
    for c in THIRDS:
        if c not in df:
            continue
        for k, p in parts.items():
            ok = p.pose_ok == 1 if c in ("sh_width", "head_height", "ear_shoulder") else p.face_ok == 1
            r[f"{c}_{k}"] = p.loc[ok, c].mean()
        r[f"{c}_close_minus_open"] = r[f"{c}_close"] - r[f"{c}_open"]
    return r


def main():
    files = sorted(SRC.glob("*.csv"))
    if not files:
        raise SystemExit(f"no frame CSVs in {SRC} - run extract_mediapipe.py first")
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(features, files, chunksize=16))
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"{len(out)} videos x {out.shape[1] - 1} features -> {OUT}")
    low = out[out.face_rate < 0.5].file_name.tolist()
    if low:
        print(f"{len(low)} videos with face in <50% of frames: {', '.join(low)}")


if __name__ == "__main__":
    main()
