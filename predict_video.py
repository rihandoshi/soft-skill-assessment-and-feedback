"""
predict_video.py  -  the final VIDEO model on ONE new video (for the demo).

    .venv\\Scripts\\python predict_video.py answer.mp4 --out answer.json
    from predict_video import VideoScorer;  s = VideoScorer();  result = s.predict("answer.mp4")   # load once, reuse

Pipeline: Py-Feat (1 fps) + MediaPipe (5 fps) -> features -> v3 models + temporal ensemble -> average -> label scale.
Needs models_v3_pm/, models_temporal_mp/, models_mediapipe/ and the packages in requirements-video.txt.

One answer only: the person-mean features are set to the answer's own features. This is what training did for people
with a single answer (the mean includes the answer itself) and was compared with three other options on VAL.

JSON: pred_<target> (label scale), pred_composite (z), components, explanation (temporal branch only), warnings.
Labels are impressions by human raters and depend strongly on answer length; not for real hiring decisions.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
MIN_FACE_RATE = 0.5


def to_constant_fps(src, dst, fps=30.0):
    """Browser recordings (webm, variable frame rate) have no reliable frame count and cannot be seeked by frame
    number. Rewrite them at a constant 30 fps using each frame's timestamp. Frames are written to a new mp4."""
    cap = cv2.VideoCapture(str(src))
    writer, prev, n, t = None, None, 0, 0.0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if writer is None:
            writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
            if not writer.isOpened():
                raise RuntimeError("cannot write the converted video")
        while prev is not None and n / fps < t:       # hold the previous frame until this one's time
            writer.write(prev)
            n += 1
        prev = img
    cap.release()
    if writer is None:
        raise ValueError(f"no frames could be read from {src}")
    writer.write(prev)
    writer.release()
    return dst


def needs_conversion(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video {path}")
    fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return Path(path).suffix.lower() != ".mp4" or not (5 <= fps <= 121) or n < 2


class VideoScorer:
    def __init__(self, v3_dir=ROOT / "models_v3_pm", temporal_dir=ROOT / "models_temporal_mp", device=None):
        v3_dir = Path(v3_dir)
        self.maps = joblib.load(v3_dir / "maps.joblib")
        if sklearn.__version__ != self.maps["versions"]["sklearn"]:
            raise SystemExit(f"models were saved with scikit-learn {self.maps['versions']['sklearn']}, this is "
                             f"{sklearn.__version__}; install that version or rerun save_video_models.py")
        self.targets = self.maps["targets"]
        self.v3 = {t: joblib.load(v3_dir / f"{t}.joblib") for t in self.targets + ["composite"]}
        from predict_temporal import TemporalEnsemble
        self.temporal = TemporalEnsemble(temporal_dir, device)
        cwd = os.getcwd()
        os.chdir(ROOT)                      # the extractor creates its cache folder relative to the project
        try:
            import extract_features_recruitview as pf     # loads the Py-Feat detector once
        finally:
            os.chdir(cwd)
        self.pf = pf

    # ------------------------------------------------------------ video -> features
    def extract(self, video, tmp):
        import extract_mediapipe as em
        pf_csv, mp_csv = Path(tmp) / "pyfeat.csv", Path(tmp) / "mediapipe.csv"
        frames = self.pf.extract_video(Path(video))
        if frames.empty:
            raise ValueError("no face found in the video")
        frames.to_csv(pf_csv, index=False)
        em._process((Path(video), mp_csv, 5.0))
        return pf_csv, mp_csv

    def features(self, pf_csv, mp_csv, video):
        from aggregate import aggregate_video, valid_mask
        from build_features_mp import features as mp_features
        from build_features_v3 import USECOLS, video_features
        frames = pd.read_csv(pf_csv)
        valid = frames[valid_mask(frames)]
        if valid.empty:
            raise ValueError("no usable face in the video")
        dur, _ = self.pf.video_stats(Path(video))
        row = dict(aggregate_video(valid))
        row.update({"n3_" + k: v for k, v in video_features(frames[[c for c in USECOLS if c in frames]]).items()})
        row.update({"mp5_" + k: v for k, v in mp_features(Path(mp_csv)).items() if k != "file_name"})
        row.update(duration_sec=dur, log_dur=np.log1p(dur))
        # one answer: person mean = this answer's own value (pm_ columns exist only in the pm models)
        row.update({c: row[c[3:]] for c in self.maps["features"] if c.startswith("pm_") and c[3:] in row})
        X = pd.DataFrame([row]).reindex(columns=self.maps["features"]).astype(float)
        return X, dur

    # ------------------------------------------------------------ features -> prediction
    def score(self, pf_csv, mp_csv, video, explain=True):
        from build_sequences_mp import CHANNELS, build_one
        from save_video_models import v3_predict
        X, dur = self.features(pf_csv, mp_csv, video)
        built = build_one(Path(mp_csv), Path(pf_csv))
        if built is None:
            raise ValueError("no frames could be read for the temporal model")
        arr, face_rate, _ = built
        pre = self.temporal.pre
        if list(CHANNELS) != list(pre["channels"]):
            raise RuntimeError("sequence channels differ from the trained model")
        T = max(pre["max_T"], len(arr))
        seq = np.full((1, T, arr.shape[1]), np.nan, np.float32)
        seq[0, :len(arr)] = arr
        static = np.array([[np.log1p(dur), face_rate]], np.float32)
        o = self.temporal.predict_details(seq, np.array([len(arr)]), static, ["log_duration", "face_rate"], occlusion=explain)
        tnames = list(pre["targets"])

        res = dict(duration_sec=round(float(dur), 2), face_rate=round(float(face_rate), 3))
        comp = {}
        for t in self.targets + ["composite"]:
            mu, sd = self.maps["z_v3"][t]
            za = (float(v3_predict(self.v3[t], X)[0]) - mu) / sd
            mu, sd = self.maps["z_temporal"][t]
            zb = (float(o["score"][0, tnames.index(t)]) - mu) / sd
            z = (za + zb) / 2
            comp[t] = dict(v3mp_z=round(za, 4), temporal_z=round(zb, 4))
            if t == "composite":
                res["pred_composite"] = z
            else:
                slope, icpt = self.maps["linear"][t]
                res[f"pred_{t}"] = slope * z + icpt
        res["components"] = comp
        res["missing_features"] = int(X.isna().sum().sum())

        warn = []
        lo, hi = self.maps["duration_range"]
        if not lo <= dur <= hi:
            warn.append(f"duration {dur:.1f} s is outside the training range {lo:.1f}-{hi:.1f} s")
        if face_rate < MIN_FACE_RATE:
            warn.append(f"a face was found in only {face_rate:.0%} of frames: the prediction is unreliable")
        if explain:
            L = len(arr)
            att = o["attn"][0, :L]
            ent = float(-(att * np.log(att + 1e-12)).sum() / np.log(max(L, 2)))
            fps = self.temporal.fps
            top = np.argsort(-att)[:5]
            res["explanation"] = dict(
                scope="temporal branch only (half of the prediction); contributions are in z units",
                length_part={t: float(o["length"][0, k]) for k, t in enumerate(tnames)},
                visual_part={t: float(o["visual"][0, k]) for k, t in enumerate(tnames)},
                group_contribution={t: {g: float(o["group_contribution"][0, gi, k])
                                        for gi, g in enumerate(self.temporal.groups)} for k, t in enumerate(tnames)},
                times_sec=[round(i / fps, 2) for i in range(L)],
                attention=[float(a) for a in att],
                top_times_sec=[round(float(i) / fps, 1) for i in top],
                attention_evenness=round(ent, 4),
                top_moments_informative=bool(ent < 0.95),
                notes=["attention_evenness 1.0 = every moment weighted equally; near 1 the top moments mean little",
                       "group_contribution = change in the prediction when the group is hidden, not its accuracy"])
            if ent >= 0.95:
                warn.append("attention is almost uniform, so the top moments should not be presented as meaningful")
        res["warnings"] = warn
        return res

    def predict(self, video, explain=True):
        video = Path(video)
        if not video.exists():
            raise FileNotFoundError(video)
        with tempfile.TemporaryDirectory() as tmp:
            src = video
            if needs_conversion(video):
                src = to_constant_fps(video, Path(tmp) / "converted.mp4")
            pf_csv, mp_csv = self.extract(src, tmp)
            res = self.score(pf_csv, mp_csv, src, explain)
        return dict(video=video.name, **res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", help="JSON file (default: <video>.json next to the current folder)")
    ap.add_argument("--no-explain", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    res = VideoScorer(device=args.device).predict(args.video, explain=not args.no_explain)
    out = Path(args.out or Path(args.video).with_suffix(".json").name)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res.items():
        if k.startswith("pred_"):
            print(f"  {k:28s} {v:+.3f}")
    for w in res["warnings"]:
        print("  WARNING:", w)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
