"""
extract_mediapipe.py  -  5 fps face + upper-body extraction with MediaPipe (Google), for temporal modelling.

    python extract_mediapipe.py --limit 5        # test on 5 videos (~20 s)
    python extract_mediapipe.py                  # all 2011 videos; resumable; ~30-60 min with 6 workers
    python extract_mediapipe.py --fps 10 --out-dir frame_features_mp10   # optional finer rate

Why MediaPipe (vs re-running Py-Feat at 5 fps):
  * ~20 ms/frame on CPU for face + pose together, so 5 fps over the whole dataset is under an hour.
  * Face Landmarker gives 478 landmarks INCLUDING IRIS centres -> eye-in-head gaze direction, eye opening
    (blinks), 52 blendshapes, and a head-pose matrix. Py-Feat's gaze was the weakest channel.
  * Pose Landmarker gives shoulders / ears / nose / wrists -> posture, lean, shrugging, hand visibility.
  RecruitView is head-and-shoulders framing (640x480): shoulders are visible, hands only sometimes.
Action Units / emotions stay from Py-Feat (1 Hz cache); build_sequences_mp.py merges both.

Output per video: frame_features_mp/recruitview/<video>.csv with time_sec + named, interpretable channels
(no raw landmark coordinates or identity data are stored). Models: models_mediapipe/*.task
Licence note: MediaPipe and these models are Apache-2.0.
"""
import argparse
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
VIDEOS = ROOT / "RecruitView2" / "videos"
MODELS = ROOT / "models_mediapipe"
FACE_MODEL = MODELS / "face_landmarker.task"
POSE_MODEL = MODELS / "pose_landmarker_full.task"

# MediaPipe face-mesh indices (subject's right eye = image left)
R_OUT, R_IN, R_UP, R_LO, R_IRIS = 33, 133, 159, 145, 468
L_OUT, L_IN, L_UP, L_LO, L_IRIS = 263, 362, 386, 374, 473
# pose indices
NOSE, L_EAR, R_EAR, L_SH, R_SH, L_WR, R_WR = 0, 7, 8, 11, 12, 15, 16


def rot_to_euler(R):
    """degrees: pitch (nod, +down), yaw (turn), roll (tilt)."""
    pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))
    roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return pitch, yaw, roll


def eye_feats(P, out_i, in_i, up_i, lo_i, iris_i):
    c1, c2 = P[out_i], P[in_i]
    width = np.linalg.norm(c1 - c2) + 1e-6
    centre = (c1 + c2) / 2
    lid_mid = (P[up_i] + P[lo_i]) / 2
    gx = (P[iris_i][0] - centre[0]) / width            # + = iris towards image right
    gy = (P[iris_i][1] - lid_mid[1]) / width           # + = iris lower (looking down)
    aperture = np.linalg.norm(P[up_i] - P[lo_i]) / width
    return gx, gy, aperture


def face_row(res, W, H):
    if not res.face_landmarks:
        return {"face_ok": 0.0}
    lm = res.face_landmarks[0]
    P = np.array([[p.x * W, p.y * H] for p in lm])     # pixels
    r = {"face_ok": 1.0}
    for b in res.face_blendshapes[0]:
        if b.category_name != "_neutral":
            r["mp_" + b.category_name] = b.score
    M = np.array(res.facial_transformation_matrixes[0])
    r["mp_pitch"], r["mp_yaw"], r["mp_roll"] = rot_to_euler(M[:3, :3])
    r["mp_tx"], r["mp_ty"], r["mp_tz"] = M[0, 3], M[1, 3], M[2, 3]
    if len(P) >= 478:
        gxr, gyr, apr = eye_feats(P, R_OUT, R_IN, R_UP, R_LO, R_IRIS)
        gxl, gyl, apl = eye_feats(P, L_OUT, L_IN, L_UP, L_LO, L_IRIS)
        r.update(iris_gx=(gxr + gxl) / 2, iris_gy=(gyr + gyl) / 2, iris_gx_diff=gxr - gxl,
                 eye_open_r=apr, eye_open_l=apl)
    x0, y0 = P.min(0)
    x1, y1 = P.max(0)
    r["mp_face_size"] = (x1 - x0) / W
    r["mp_face_cx"] = (x0 + x1) / 2 / W - 0.5
    r["mp_face_cy"] = (y0 + y1) / 2 / H - 0.5
    return r


def pose_row(res, W, H):
    if not res.pose_landmarks:
        return {"pose_ok": 0.0}
    lm = res.pose_landmarks[0]
    P = np.array([[p.x * W, p.y * H] for p in lm])
    vis = np.array([p.visibility for p in lm])
    inside = (P[:, 0] >= 0) & (P[:, 0] < W) & (P[:, 1] >= 0) & (P[:, 1] < H)
    r = {"pose_ok": 1.0, "sh_vis": float(min(vis[L_SH], vis[R_SH]))}
    sw = np.linalg.norm(P[L_SH] - P[R_SH]) + 1e-6
    sc = (P[L_SH] + P[R_SH]) / 2
    r["sh_width"] = sw / W                                    # closer to camera / leaning in -> larger
    r["sh_cx"], r["sh_cy"] = sc[0] / W - 0.5, sc[1] / H - 0.5
    d = P[L_SH] - P[R_SH]
    r["sh_tilt"] = math.degrees(math.atan2(d[1], d[0]))       # 0 = level shoulders
    r["head_lean_x"] = (P[NOSE][0] - sc[0]) / sw              # sideways lean of head over shoulders
    r["head_height"] = (sc[1] - P[NOSE][1]) / sw              # lower = slouch / head forward
    r["ear_shoulder"] = ((P[L_SH][1] - P[L_EAR][1]) + (P[R_SH][1] - P[R_EAR][1])) / 2 / sw  # lower = shrug
    for side, wi in (("l", L_WR), ("r", R_WR)):
        seen = float(vis[wi] > 0.5 and inside[wi])
        r[f"wrist_{side}_vis"] = seen
        r[f"wrist_{side}_x"] = (P[wi][0] - sc[0]) / sw if seen else np.nan
        r[f"wrist_{side}_y"] = (P[wi][1] - sc[1]) / sw if seen else np.nan
    return r


def quiet_worker():
    """Pool initializer: send this worker's native stderr (fd 2) to the null device.
    MediaPipe/LiteRT print hundreds of harmless INFO/WARNING lines per video from C++ ("Sparsity tensors may
    not yet be fully supported", "XNNPACK CPU accelerator registered", ...), which Python logging settings
    cannot silence. Real failures still reach the main process: process() catches exceptions and returns them,
    and the main process prints FAILED lines on stdout."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)


def process(args):
    """Never raises: one unreadable video must not kill the whole worker pool (errors are logged and retried
    on the next run, because no CSV is written for that video)."""
    try:
        return _process(args)
    except Exception as e:  # noqa: BLE001
        return args[0].name, -1, f"{type(e).__name__}: {e}", 0.0


def _process(args):
    video, out_csv, fps_target = args
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision as V
    fo = V.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(FACE_MODEL)),
                                 running_mode=V.RunningMode.VIDEO, num_faces=1,
                                 output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    po = V.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(POSE_MODEL)),
                                 running_mode=V.RunningMode.VIDEO, num_poses=1)
    t0 = time.time()
    rows = []
    with V.FaceLandmarker.create_from_options(fo) as fl, V.PoseLandmarker.create_from_options(po) as pl:
        cap = cv2.VideoCapture(str(video))
        vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        step = max(1, int(round(vfps / fps_target)))
        i = 0
        while cap.grab():
            if i % step == 0:
                ok, img = cap.retrieve()
                if ok:
                    im = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    ts = int(round(i / vfps * 1000))
                    r = {"frame": i, "time_sec": i / vfps}
                    r.update(face_row(fl.detect_for_video(im, ts), W, H))
                    r.update(pose_row(pl.detect_for_video(im, ts), W, H))
                    rows.append(r)
            i += 1
        cap.release()
    df = pd.DataFrame(rows)
    tmp = out_csv.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, out_csv)          # atomic: an interrupted run never leaves a half-written file
    face_rate = df["face_ok"].mean() if len(df) else 0.0
    return video.name, len(df), face_rate, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--out-dir", default="frame_features_mp")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verbose", action="store_true", help="show MediaPipe's native log output (very noisy)")
    args = ap.parse_args()
    for m in (FACE_MODEL, POSE_MODEL):
        if not m.exists():
            raise SystemExit(f"missing {m} - see VIDEO_BRANCH.md for the download links")
    out = ROOT / args.out_dir / "recruitview"
    out.mkdir(parents=True, exist_ok=True)
    vids = sorted(VIDEOS.glob("*.mp4"))
    if args.limit:
        vids = vids[:args.limit]
    todo = [(v, out / (v.stem + ".csv"), args.fps) for v in vids if not (out / (v.stem + ".csv")).exists()]
    print(f"{len(vids)} videos, {len(vids) - len(todo)} already done, {len(todo)} to process "
          f"at {args.fps} fps with {args.workers} workers -> {out}")
    t0 = time.time()
    failed = []
    with Pool(args.workers, initializer=None if args.verbose else quiet_worker) as pool:
        for k, (name, n, fr, dt) in enumerate(pool.imap_unordered(process, todo), 1):
            if n < 0:
                failed.append((name, fr))
                print(f"  FAILED {name}: {fr}", flush=True)
                continue
            if k % 25 == 0 or k == len(todo) or args.limit:
                el = time.time() - t0
                print(f"  {k}/{len(todo)}  {name}: {n} frames, face {fr:.0%}, {dt:.1f}s   "
                      f"(elapsed {el / 60:.1f} min, ETA {el / k * (len(todo) - k) / 60:.1f} min)", flush=True)
    if failed:
        (out.parent / "failed_videos.txt").write_text("\n".join(f"{n}\t{e}" for n, e in failed))
        print(f"{len(failed)} videos failed (listed in {out.parent / 'failed_videos.txt'}); rerun to retry them")
    print("done")


if __name__ == "__main__":
    main()
