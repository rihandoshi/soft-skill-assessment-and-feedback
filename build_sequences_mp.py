"""
build_sequences_mp.py  -  5 fps sequences: MediaPipe face + gaze + pose (5 fps) merged with Py-Feat AUs/emotions (1 Hz).

Prerequisites:  python extract_mediapipe.py      (frame_features_mp/recruitview/*.csv)
                frame_features/recruitview/*.csv (existing Py-Feat 1 Hz cache)
Run:            python build_sequences_mp.py     -> sequences_recruitview_mp.npz   (~3-5 min)
Then:           python train_temporal.py --seq sequences_recruitview_mp.npz --tag mp

Channel groups (named, interpretable -> explanations stay "what" + "when"):
  au, emotion, valence_arousal   Py-Feat, 1 Hz, linearly interpolated onto the 5 fps grid (slow channels)
  head_pose                      MediaPipe head rotation (pitch/yaw/roll) + translation
  gaze                           iris-based eye-in-head gaze (x, y, left-right difference) + eyeLook blendshapes
  eye                            eye opening (blinks) + blink/squint/wide blendshapes
  brow | mouth (+jaw) | cheek_nose   MediaPipe blendshapes
  framing                        face size and centre
  posture                        shoulder width/centre/tilt, head lean & height over shoulders, ear-shoulder (shrug)
  hands                          wrist visibility and position relative to shoulders (when in frame)
  motion                         frame-to-frame movement of head rotation, face centre, shoulders, wrists
  valid                          face_ok / pose_ok / pyfeat_ok  (1 seen, 0.5 interpolated, 0 missing)
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from build_features_v3 import AUS, EMO, VA

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)  # column-by-column frame building is fine here

ROOT = Path(__file__).resolve().parent
MP_CACHE = ROOT / "frame_features_mp" / "recruitview"
PF_CACHE = ROOT / "frame_features" / "recruitview"
META = ROOT / "RecruitView2" / "metadata.jsonl"
SPLIT_DIR = ROOT / "RecruitView2" / "Split Dataset"
FEATS = ROOT / "features_recruitview.csv"
OUT = ROOT / "sequences_recruitview_mp.npz"

TARGETS = ["confidence_score", "speaking_skills", "answer_score", "facial_expression",
           "overall_performance", "extraversion", "interview_score"]
FPS = 5.0
MAX_SEC = 120
GAP_FILL_SEC = 1.0      # interpolate MediaPipe gaps up to 1 s
PF_MAX_DIST = 1.5       # use a Py-Feat value only within 1.5 s of a detected Py-Feat frame

BS = ['browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'cheekPuff',
      'cheekSquintLeft', 'cheekSquintRight', 'eyeBlinkLeft', 'eyeBlinkRight', 'eyeLookDownLeft',
      'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight',
      'eyeLookUpLeft', 'eyeLookUpRight', 'eyeSquintLeft', 'eyeSquintRight', 'eyeWideLeft', 'eyeWideRight',
      'jawForward', 'jawLeft', 'jawOpen', 'jawRight', 'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight',
      'mouthFrownLeft', 'mouthFrownRight', 'mouthFunnel', 'mouthLeft', 'mouthLowerDownLeft',
      'mouthLowerDownRight', 'mouthPressLeft', 'mouthPressRight', 'mouthPucker', 'mouthRight',
      'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper', 'mouthSmileLeft',
      'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight', 'mouthUpperUpLeft', 'mouthUpperUpRight',
      'noseSneerLeft', 'noseSneerRight']
mp_ = lambda names: ["mp_" + n for n in names]
FACE_COLS = mp_(BS) + ["mp_pitch", "mp_yaw", "mp_roll", "mp_tx", "mp_ty", "mp_tz", "iris_gx", "iris_gy",
                       "iris_gx_diff", "eye_open_r", "eye_open_l", "mp_face_size", "mp_face_cx", "mp_face_cy"]
POSE_COLS = ["sh_vis", "sh_width", "sh_cx", "sh_cy", "sh_tilt", "head_lean_x", "head_height", "ear_shoulder"]
HAND_COLS = ["wrist_l_vis", "wrist_r_vis", "wrist_l_x", "wrist_l_y", "wrist_r_x", "wrist_r_y"]
MOTION_COLS = ["mot_head_rot", "mot_face_pos", "mot_shoulders", "mot_wrists"]

GROUPS = {
    "au": AUS,
    "emotion": EMO,
    "valence_arousal": VA,
    "head_pose": ["mp_pitch", "mp_yaw", "mp_roll", "mp_tx", "mp_ty", "mp_tz"],
    "gaze": ["iris_gx", "iris_gy", "iris_gx_diff"] + mp_([b for b in BS if b.startswith("eyeLook")]),
    "eye": ["eye_open_r", "eye_open_l"] + mp_([b for b in BS if b.startswith(("eyeBlink", "eyeSquint", "eyeWide"))]),
    "brow": mp_([b for b in BS if b.startswith("brow")]),
    "mouth": mp_([b for b in BS if b.startswith(("mouth", "jaw"))]),
    "cheek_nose": mp_([b for b in BS if b.startswith(("cheek", "nose"))]),
    "framing": ["mp_face_size", "mp_face_cx", "mp_face_cy"],
    "posture": POSE_COLS,
    "hands": HAND_COLS,
    "motion": MOTION_COLS,
    "valid": ["face_ok", "pose_ok", "pyfeat_ok"],
}
CHANNELS = [c for g in GROUPS.values() for c in g]


def interp_gaps(s, limit):
    return s.interpolate(limit=limit, limit_area="inside")


def build_one(mp_csv, pf_csv):
    d = pd.read_csv(mp_csv).sort_values("time_sec").reset_index(drop=True)
    d = d[d.time_sec < MAX_SEC]
    if len(d) == 0:
        return None
    out = pd.DataFrame(index=d.index)
    lim = int(GAP_FILL_SEC * FPS)
    face_ok = d.get("face_ok", pd.Series(0.0, index=d.index)).fillna(0).values > 0
    pose_ok = (d.get("pose_ok", pd.Series(0.0, index=d.index)).fillna(0).values > 0) & \
              (d.get("sh_vis", pd.Series(0.0, index=d.index)).fillna(0).values > 0.5)
    for c in FACE_COLS:
        v = d[c].where(face_ok) if c in d else pd.Series(np.nan, index=d.index)
        out[c] = interp_gaps(v, lim)
    for c in POSE_COLS:
        v = d[c].where(pose_ok) if c in d else pd.Series(np.nan, index=d.index)
        out[c] = interp_gaps(v, lim)
    for c in HAND_COLS:   # hands: no interpolation; visibility flags are 0 when not seen
        v = d[c] if c in d else pd.Series(np.nan, index=d.index)
        out[c] = v.where(pose_ok) if c.endswith(("_x", "_y")) else v.where(pose_ok, 0.0).fillna(0.0)
    # motion channels (per second units)
    dt = np.r_[np.nan, np.diff(d.time_sec.values)]
    rot = out[["mp_pitch", "mp_yaw", "mp_roll"]].diff().abs().sum(axis=1, min_count=1)
    out["mot_head_rot"] = rot / dt
    out["mot_face_pos"] = np.hypot(out.mp_face_cx.diff(), out.mp_face_cy.diff()) / dt
    out["mot_shoulders"] = np.hypot(out.sh_cx.diff(), out.sh_cy.diff()) / dt
    wl = np.hypot(out.wrist_l_x.diff(), out.wrist_l_y.diff())
    wr = np.hypot(out.wrist_r_x.diff(), out.wrist_r_y.diff())
    out["mot_wrists"] = (pd.concat([wl, wr], axis=1).max(axis=1) / dt).fillna(0.0)
    # Py-Feat 1 Hz -> 5 fps grid (linear interpolation, only near real detections)
    pf_ok = np.zeros(len(d))
    if pf_csv.exists():
        pf = pd.read_csv(pf_csv, usecols=lambda c: c in set(AUS + EMO + VA + ["time_sec"])).sort_values("time_sec")
        pf = pf[pf[AUS].notna().any(axis=1)]
        if len(pf):
            t_pf, t = pf.time_sec.values, d.time_sec.values
            near = np.min(np.abs(t[:, None] - t_pf[None, :]), axis=1) <= PF_MAX_DIST
            for c in AUS + EMO + VA:
                ok = pf[c].notna().values
                out[c] = np.where(near, np.interp(t, t_pf[ok], pf[c].values[ok]) if ok.any() else np.nan, np.nan)
            pf_ok = near.astype(float)
    for c in AUS + EMO + VA:
        if c not in out:
            out[c] = np.nan
    face_interp = (~face_ok) & out["mp_yaw"].notna().values
    pose_interp = (~pose_ok) & out["sh_width"].notna().values
    out["face_ok"] = np.where(face_ok, 1.0, np.where(face_interp, 0.5, 0.0))
    out["pose_ok"] = np.where(pose_ok, 1.0, np.where(pose_interp, 0.5, 0.0))
    out["pyfeat_ok"] = pf_ok
    return out[CHANNELS].values.astype(np.float32), float(face_ok.mean()), float(pose_ok.mean())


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
    dur = pd.read_csv(FEATS, usecols=["file_name", "duration_sec"])
    dur["file_name"] = dur.file_name.astype(str).str.split("/").str[-1]
    meta = meta.merge(dur, on="file_name", how="left")

    N, C, T = len(meta), len(CHANNELS), int(MAX_SEC * FPS)
    X = np.full((N, T, C), np.nan, np.float32)
    L = np.zeros(N, np.int32)
    face_rate = np.zeros(N, np.float32); pose_rate = np.zeros(N, np.float32)
    missing = 0
    for i, fn in enumerate(meta.file_name):
        stem = Path(fn).stem
        mp_csv = MP_CACHE / f"{stem}.csv"
        if not mp_csv.exists():
            missing += 1
            continue
        r = build_one(mp_csv, PF_CACHE / f"{stem}.csv")
        if r is None:
            continue
        arr, face_rate[i], pose_rate[i] = r
        X[i, :len(arr)] = arr
        L[i] = len(arr)
        if (i + 1) % 250 == 0:
            print(f"  {i + 1}/{N}", flush=True)
    if missing:
        print(f"WARNING: {missing} videos have no MediaPipe file yet (run extract_mediapipe.py to finish)")
    Tmax = int(np.ceil(max(L.max(), 8) / 8) * 8)
    X = X[:, :Tmax]
    dur_sec = meta.duration_sec.fillna(pd.Series(L / FPS, index=meta.index)).values
    static = np.c_[np.log1p(dur_sec), face_rate].astype(np.float32)
    np.savez_compressed(
        OUT, X=X, lengths=L, static=static, static_names=np.array(["log_duration", "face_rate"]),
        Y=meta[TARGETS].values.astype(np.float32), targets=np.array(TARGETS),
        ids=meta["id"].values, user_no=meta.user_no.values, split=np.array(meta.split.tolist(), dtype="U5"),
        file_name=meta.file_name.values.astype(str), channels=np.array(CHANNELS),
        groups_json=np.array(json.dumps(GROUPS)), fps=np.array(FPS))
    have = L > 0
    print(f"wrote {OUT.name}: {N} videos ({have.sum()} with frames), T<={Tmax} ({Tmax / FPS:.0f} s at {FPS:g} fps), "
          f"{C} channels in {len(GROUPS)} groups; mean face rate {face_rate[have].mean():.1%}, "
          f"shoulders visible {pose_rate[have].mean():.1%}")


if __name__ == "__main__":
    main()
