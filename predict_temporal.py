"""
predict_temporal.py  -  load a trained temporal ensemble and return predictions WITH the raw material for
an explainability layer. This is the interface a future explanation module / UI should call.

    python predict_temporal.py --tag mp --ids 5 120 1999
    python predict_temporal.py --tag mp --split test
    python predict_temporal.py --tag 1hz --ids 5            # the 1 Hz model (uses sequences_recruitview.npz)

For each video (label units unless noted):
  score[target]              ensemble prediction (mean over all saved fold x seed x arch models)
  length_part[target]        contribution of the fixed length head (log duration)              - z units
  visual_part[target]        contribution of the face/head/body sequence beyond length          - z units
  attention / times_sec      weight per time step (mean over heads and models; sums to 1)      -> "when"
  top_times_sec              the 5 moments with the highest attention
  group_contribution[target] change in score when a channel group is hidden (occlusion), z units -> "what"
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from temporal_models import TemporalScorer, apply_norm

ROOT = Path(__file__).resolve().parent
SEQ_FOR_TAG = {"mp": "sequences_recruitview_mp.npz", "1hz": "sequences_recruitview.npz"}


class TemporalEnsemble:
    def __init__(self, models_dir, device=None):
        self.dir = Path(models_dir)
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.pre = json.loads((self.dir / "preprocess.json").read_text())
        self.groups = list(self.pre["group_index"])
        self.fps = float(self.pre.get("fps", 1.0))
        self.models = []
        for p in sorted(self.dir.glob("*/f*_s*.pt")):
            ck = torch.load(p, map_location=self.dev, weights_only=False)
            m = TemporalScorer(self.pre["group_index"], ck["n_static"], ck["n_out"], arch=ck["arch"],
                               **ck.get("cfg", {})).to(self.dev)
            m.load_state_dict(ck["state_dict"]); m.eval()
            self.models.append(m)
        if not self.models:
            raise SystemExit(f"no models found in {self.dir}")

    def prepare(self, X_raw, lengths, static_raw, static_names):
        pre = self.pre
        Xn, M = apply_norm(X_raw, lengths, np.array(pre["ch_mean"], np.float32), np.array(pre["ch_std"], np.float32))
        st = static_raw[:, [list(static_names).index(n) for n in pre["static_names"]]]
        S = (st - np.array(pre["static_mean"])) / np.array(pre["static_std"])
        t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=self.dev)
        return t(Xn), t(M, torch.bool), t(S.astype(np.float32))

    @torch.no_grad()
    def predict_details(self, X_raw, lengths, static_raw, static_names, occlusion=True):
        x, m, s = self.prepare(X_raw, lengths, static_raw, static_names)
        B, G = x.shape[0], len(self.groups)
        acc = dict(pred=0, visual=0, length=0, attn=0)
        occ = torch.zeros(G, B, len(self.pre["targets"]), device=self.dev)
        for mod in self.models:
            o = mod(x, m, s)
            for k in ("pred", "visual", "length"):
                acc[k] = acc[k] + o[k]
            acc["attn"] = acc["attn"] + o["attn"].mean(1)
            if occlusion:
                for g in range(G):
                    keep = torch.ones(B, G, device=self.dev); keep[:, g] = 0
                    occ[g] += o["pred"] - mod(x, m, s, keep)["pred"]
        n = len(self.models)
        out = {k: (v / n).cpu().numpy() for k, v in acc.items()}
        out["group_contribution"] = (occ / n).permute(1, 0, 2).cpu().numpy()  # B,G,K
        out["score"] = out["pred"] * np.array(self.pre["y_std"]) + np.array(self.pre["y_mean"])
        out["mask"] = m.cpu().numpy()
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="mp", help="mp or 1hz (selects models_temporal_<tag>/ and the sequence file)")
    ap.add_argument("--ids", nargs="*", type=int)
    ap.add_argument("--split", choices=["train", "val", "test"])
    ap.add_argument("--models-dir", default=None)
    ap.add_argument("--seq", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    models_dir = Path(args.models_dir or ROOT / f"models_temporal_{args.tag}")
    seq = ROOT / (args.seq or SEQ_FOR_TAG.get(args.tag, SEQ_FOR_TAG["mp"]))
    out_path = Path(args.out or ROOT / f"results_temporal_{args.tag}" / "explanations.json")

    z = np.load(seq)
    ids = z["ids"]
    if args.ids:
        sel = np.where(np.isin(ids, args.ids))[0]
    elif args.split:
        sel = np.where(z["split"] == args.split)[0]
    else:
        raise SystemExit("give --ids or --split")
    ens = TemporalEnsemble(models_dir)
    targets = ens.pre["targets"]
    records = []
    for i0 in range(0, len(sel), 32):
        b = sel[i0:i0 + 32]
        o = ens.predict_details(z["X"][b], z["lengths"][b], z["static"][b], z["static_names"])
        for j, i in enumerate(b):
            L = int(o["mask"][j].sum())
            att = o["attn"][j, :L]
            top = np.argsort(-att)[:5]
            records.append(dict(
                id=int(ids[i]), file_name=str(z["file_name"][i]), split=str(z["split"][i]),
                length_sec=round(L / ens.fps, 1), fps=ens.fps,
                score={t: float(o["score"][j, k]) for k, t in enumerate(targets)},
                length_part={t: float(o["length"][j, k]) for k, t in enumerate(targets)},
                visual_part={t: float(o["visual"][j, k]) for k, t in enumerate(targets)},
                times_sec=[round(t / ens.fps, 2) for t in range(L)],
                attention=[round(float(a), 5) for a in att],
                top_times_sec=[round(float(t) / ens.fps, 1) for t in top],
                group_contribution={t: {g: round(float(o["group_contribution"][j, gi, k]), 4)
                                        for gi, g in enumerate(ens.groups)} for k, t in enumerate(targets)}))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=1))
    print(f"{len(ens.models)} models, {len(records)} videos -> {out_path}")
    for r in records[:3]:
        gc = r["group_contribution"]["composite"]
        top = sorted(gc.items(), key=lambda kv: -abs(kv[1]))[:4]
        print(f"  id {r['id']} ({r['length_sec']} s): composite z={r['score']['composite']:+.2f} "
              f"(length {r['length_part']['composite']:+.2f}, visual {r['visual_part']['composite']:+.2f}); "
              f"top moments {r['top_times_sec']} s; groups {', '.join(f'{g} {v:+.2f}' for g, v in top)}")


if __name__ == "__main__":
    main()
