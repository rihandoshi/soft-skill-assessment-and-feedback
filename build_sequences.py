"""
build_sequences.py  -  turn the Py-Feat frame cache into one compact sequence file for temporal models.

Reads  frame_features/recruitview/<video>.csv   (1 frame per second, already extracted)
Writes sequences_recruitview.npz                (~50-80 MB, loads in a second)

Per video: a [T, C] array of interpretable per-second channels, organised in NAMED GROUPS so an
explainability layer can later say "gaze in seconds 12-18" or "mouth group contributed +0.2":

  au (20 AUs) | emotion (7) | valence_arousal (2) | head_pose (Pitch/Roll/Yaw + head X/Y/Z per face width)
  gaze (gaze angles + eyeLook* blendshapes) | eye (blink/squint/wide) | brow | mouth (+ jaw)
  cheek_nose | framing (face size, centre x/y, detector score) | valid (1 detected, 0.5 interpolated, 0 missing)

Deliberately NOT included: identity embeddings, raw landmarks / 3D mesh (appearance, fairness risk).
Short detection gaps (<=2 s) are linearly interpolated; longer gaps stay missing (valid=0).
No normalisation here: train_temporal.py fits it on TRAIN users only.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_features_v3 import AUS, EMO, VA, BLEND

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "frame_features" / "recruitview"
META = ROOT / "RecruitView2" / "metadata.jsonl"
SPLIT_DIR = ROOT / "RecruitView2" / "Split Dataset"
FEATS = ROOT / "features_recruitview.csv"
OUT = ROOT / "sequences_recruitview.npz"

TARGETS = ["confidence_score", "speaking_skills", "answer_score", "facial_expression",
           "overall_performance", "extraversion", "interview_score"]
MAX_T = 128      # longest video is ~93 s at 1 Hz
GAP_FILL = 2     # interpolate gaps of up to this many frames

GAZE_BS = [b for b in BLEND if b.startswith("eyeLook")]
EYE_BS = [b for b in BLEND if b.startswith(("eyeBlink", "eyeSquint", "eyeWide"))]
BROW_BS = [b for b in BLEND if b.startswith("brow")]
MOUTH_BS = [b for b in BLEND if b.startswith(("mouth", "jaw"))]
CHEEK_BS = [b for b in BLEND if b.startswith(("cheek", "nose"))]

GROUPS = {
    "au": AUS,
    "emotion": EMO,
    "valence_arousal": VA,
    "head_pose": ["Pitch", "Roll", "Yaw", "head_x", "head_y", "head_z"],
    "gaze": ["gaze_pitch", "gaze_yaw", "gaze_angle"] + GAZE_BS,
    "eye": EYE_BS,
    "brow": BROW_BS,
    "mouth": MOUTH_BS,
    "cheek_nose": CHEEK_BS,
    "framing": ["face_size", "face_cx", "face_cy", "FaceScore"],
    "valid": ["valid"],
}
CHANNELS = [c for g in GROUPS.values() for c in g]
RAW_NEEDED = set(AUS + EMO + VA + BLEND + ["Pitch", "Roll", "Yaw", "X", "Y", "Z", "gaze_pitch", "gaze_yaw",
                                          "gaze_angle", "FaceRectX", "FaceRectY", "FaceRectWidth",
                                          "FaceRectHeight", "FaceScore", "FrameWidth", "FrameHeight",
                                          "frame", "time_sec"])


def video_to_array(df):
    if "time_sec" in df:
        df = df.sort_values("time_sec")
    elif "frame" in df:
        df = df.sort_values("frame")
    df = df.reset_index(drop=True).iloc[:MAX_T]
    detected = df[AUS].notna().any(axis=1).values
    fw = df["FrameWidth"].replace(0, np.nan)
    fh = df["FrameHeight"].replace(0, np.nan)
    w = df["FaceRectWidth"].replace(0, np.nan)
    d = pd.DataFrame(index=df.index)
    for c in AUS + EMO + VA + BLEND + ["Pitch", "Roll", "Yaw", "gaze_pitch", "gaze_yaw", "gaze_angle", "FaceScore"]:
        d[c] = df[c] if c in df else np.nan
    d["head_x"], d["head_y"], d["head_z"] = df["X"] / w, df["Y"] / w, df["Z"] / w
    d["face_size"] = w / fw
    d["face_cx"] = (df["FaceRectX"] + w / 2) / fw - 0.5
    d["face_cy"] = (df["FaceRectY"] + df["FaceRectHeight"] / 2) / fh - 0.5
    d.loc[~detected, :] = np.nan
    filled = d.interpolate(limit=GAP_FILL, limit_area="inside")
    interp = (~detected) & filled[AUS].notna().any(axis=1).values
    filled["valid"] = np.where(detected, 1.0, np.where(interp, 0.5, 0.0))
    return filled[CHANNELS].values.astype(np.float32), float(detected.mean()) if len(df) else 0.0


def main():
    meta = pd.read_json(META, lines=True)
    meta["id"] = meta["id"].astype(int)
    meta["user_no"] = meta.user_no.astype(int)
    meta["file_name"] = meta.file_name.astype(str).str.split("/").str[-1]
    split = {}
    for s in ["train", "val", "test"]:
        for u in (SPLIT_DIR / f"{s}_users.txt").read_text().split():
            split[int(u)] = s
    meta["split"] = meta.user_no.map(split)
    assert meta.split.notna().all(), "user missing from split files"
    dur = pd.read_csv(FEATS, usecols=["file_name", "duration_sec"])
    dur["file_name"] = dur.file_name.astype(str).str.split("/").str[-1]
    meta = meta.merge(dur, on="file_name", how="left")

    N, C = len(meta), len(CHANNELS)
    X = np.full((N, MAX_T, C), np.nan, np.float32)
    L = np.zeros(N, np.int32)
    face_rate = np.zeros(N, np.float32)
    for i, fn in enumerate(meta.file_name):
        f = CACHE / (Path(fn).stem + ".csv")
        if not f.exists():
            continue
        df = pd.read_csv(f, usecols=lambda c: c in RAW_NEEDED)
        if len(df) == 0:
            continue
        arr, fr = video_to_array(df)
        X[i, :len(arr)] = arr
        L[i] = len(arr)
        face_rate[i] = fr
        if (i + 1) % 250 == 0:
            print(f"  {i + 1}/{N}", flush=True)
    dur_sec = meta.duration_sec.fillna(pd.Series(L, index=meta.index).astype(float)).values
    static = np.c_[np.log1p(dur_sec), face_rate].astype(np.float32)
    np.savez_compressed(
        OUT, X=X, lengths=L, static=static, static_names=np.array(["log_duration", "face_rate"]),
        Y=meta[TARGETS].values.astype(np.float32), targets=np.array(TARGETS),
        ids=meta["id"].values, user_no=meta.user_no.values, split=np.array(meta.split.tolist(), dtype="U5"),
        file_name=meta.file_name.values.astype(str), channels=np.array(CHANNELS),
        groups_json=np.array(json.dumps(GROUPS)))
    print(f"wrote {OUT.name}: {N} videos, T<= {MAX_T}, {C} channels in {len(GROUPS)} groups; "
          f"videos with no frames: {(L == 0).sum()}; median length {int(np.median(L))} s")


if __name__ == "__main__":
    main()
