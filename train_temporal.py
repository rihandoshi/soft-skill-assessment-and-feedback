"""
train_temporal.py  -  temporal (sequence) models on RecruitView, TEAM split, explainability-ready.

Inputs (pick one with --seq):
    sequences_recruitview.npz      1 Hz Py-Feat channels          (python build_sequences.py)
    sequences_recruitview_mp.npz   5 fps MediaPipe face/gaze/pose + Py-Feat AUs  (python build_sequences_mp.py)

Run:
    python train_temporal.py --seq sequences_recruitview_mp.npz --tag mp --quick   # smoke test, ~2-3 min
    python train_temporal.py --seq sequences_recruitview_mp.npz --tag mp           # full: 3 archs x 5 folds x 3 seeds
    python train_temporal.py --tag 1hz                                             # same recipe on the 1 Hz data (baseline)
    add --resume to skip models already saved;  --archs tcn --seeds 5  etc.
Outputs go to models_temporal_<tag>/ and results_temporal_<tag>/ so runs never overwrite each other.

Protocol (no test leakage):
  * TRAIN users only for fitting and early stopping: 5-fold GroupKFold by user inside TRAIN. Train rows get
    out-of-fold predictions; VAL/TEST predictions = average of all fold x seed models. VAL = choose, TEST = report.
  * All normalisation (channels, length input, targets) fitted on TRAIN users only.
Model: pred = length_part + visual_part. length_part = least-squares fit on log length (fixed per fold,
frozen); the sequence model learns only what length does not explain (identifiable decomposition).

Round-2 changes (after the first 1 Hz run peaked at epoch 6-12 and the shuffle test showed no use of order):
  * early stopping / best epoch chosen on BEYOND-LENGTH signal: mean Pearson of the visual part with the
    length-residualised targets on the inner held-out users (plain Pearson was dominated by the fixed
    length part, so epoch choice was noise).
  * smaller, more regularised models by default (d_model 64, dropout 0.4, wd 0.1, lr 5e-4, batch 64).
  * stacking with the v3 summary model uses the temporal VISUAL part only (length is not counted twice).
Controls reported: test Pearson, beyond-length partial r, visual-part r, shuffle test (frames permuted in
time at prediction; if r does not drop, order is not used), length-only baseline.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

from temporal_models import ARCH_DEFAULTS, TemporalScorer, apply_norm, count_params, fit_norm

ROOT = Path(__file__).resolve().parent
V3_PREDS = ROOT / "results_v3" / "preds_v3_pm.csv"
STATIC_USE = ["log_duration"]


# ---------------------------------------------------------------- args
def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="sequences_recruitview.npz")
    ap.add_argument("--tag", default=None, help="suffix for output folders (default: from --seq)")
    ap.add_argument("--archs", nargs="+", default=["tcn", "gru", "transformer"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--d-model", type=int, default=None, help="override model width (default 64)")
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--group-drop", type=float, default=0.15)
    ap.add_argument("--crop-min", type=float, default=0.5, help="min fraction of the video kept by random crop")
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-stack", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    a.seq = ROOT / a.seq
    a.tag = a.tag or ("mp" if "_mp" in a.seq.stem else "1hz")
    suffix = a.tag + ("_quick" if a.quick else "")
    a.model_dir, a.out = ROOT / f"models_temporal_{suffix}", ROOT / f"results_temporal_{suffix}"
    if a.quick:
        a.folds, a.seeds, a.epochs, a.patience = 2, 1, 12, 6
    a.model_cfg = {k: v for k, v in dict(d_model=a.d_model, depth=a.depth, dropout=a.dropout).items() if v is not None}
    return a


# ---------------------------------------------------------------- data
def load_data(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["groups"] = json.loads(str(d.pop("groups_json")))
    d["channels"] = list(d["channels"])
    d["targets"] = list(d["targets"])
    d["fps"] = float(d["fps"]) if "fps" in d else 1.0
    return d


def prepare(d):
    tr = d["split"] == "train"
    mean, std = fit_norm(d["X"], d["lengths"], tr, d["channels"])
    Xn, M = apply_norm(d["X"], d["lengths"], mean, std)
    keep = [list(d["static_names"]).index(n) for n in STATIC_USE]
    static = d["static"][:, keep]
    s_mean, s_std = static[tr].mean(0), static[tr].std(0) + 1e-6
    S = ((static - s_mean) / s_std).astype(np.float32)
    Y = d["Y"].copy()
    lo, hi = np.nanpercentile(Y[tr], 2, axis=0), np.nanpercentile(Y[tr], 98, axis=0)
    Yw = np.clip(Y, lo, hi)
    y_mean, y_std = np.nanmean(Yw[tr], 0), np.nanstd(Yw[tr], 0)
    Z = (Yw - y_mean) / y_std
    comp = np.nanmean(Z, 1)
    c_mean, c_std = comp[tr].mean(), comp[tr].std()
    Z = np.c_[Z, (comp - c_mean) / c_std].astype(np.float32)
    ch = d["channels"]
    group_index = {g: [ch.index(c) for c in cols] for g, cols in d["groups"].items()}
    pre = dict(channels=ch, groups=d["groups"], group_index=group_index, fps=d["fps"],
               ch_mean=mean.tolist(), ch_std=std.tolist(),
               static_names=STATIC_USE, static_mean=s_mean.tolist(), static_std=s_std.tolist(),
               targets=d["targets"] + ["composite"], y_lo=lo.tolist(), y_hi=hi.tolist(),
               y_mean=y_mean.tolist() + [0.0], y_std=y_std.tolist() + [1.0],
               composite=dict(labels=d["targets"], mean=float(c_mean), std=float(c_std)),
               split_files="RecruitView2/Split Dataset/{train,val,test}_users.txt",
               max_T=int(d["X"].shape[1]))
    return Xn, M, S, Z, pre


# ---------------------------------------------------------------- augmentation (on GPU, vectorised)
def augment(x, m, args, gen):
    B, T, C = x.shape
    dev = x.device
    lens = m.sum(1)
    min_len = max(2, int(round(5 * args.fps)))  # never crop below ~5 s
    frac = torch.empty(B, device=dev).uniform_(args.crop_min, 1.0, generator=gen)
    new_len = torch.maximum((lens.float() * frac).round().long(), torch.minimum(lens, torch.full_like(lens, min_len)))
    start = (torch.rand(B, device=dev, generator=gen) * (lens - new_len + 1).float()).floor().long()
    idx = (start[:, None] + torch.arange(T, device=dev)[None]).clamp(max=T - 1)
    x = torch.gather(x, 1, idx[..., None].expand(-1, -1, C))
    m = torch.arange(T, device=dev)[None] < new_len[:, None]
    if torch.rand(1, generator=gen, device=dev).item() < 0.5:   # time warp, one factor per batch
        f = float(torch.empty(1, device=dev).uniform_(0.8, 1.25, generator=gen))
        nt = max(2, int(round(T * f)))
        x = F.interpolate(x.transpose(1, 2), size=nt, mode="linear", align_corners=False).transpose(1, 2)
        m = F.interpolate(m.float()[:, None], size=nt, mode="nearest")[:, 0] > 0.5
        if nt >= T:
            x, m = x[:, :T], m[:, :T]
        else:
            x = F.pad(x, (0, 0, 0, T - nt))
            m = F.pad(m, (0, T - nt), value=False)
    m[:, 0] = True
    lens = m.sum(1)
    span = (torch.rand(B, device=dev, generator=gen) * 0.15 * lens.float()).long()
    s0 = (torch.rand(B, device=dev, generator=gen) * (lens - span).clamp(min=1).float()).long()
    t = torch.arange(T, device=dev)[None]
    x = x.masked_fill(((t >= s0[:, None]) & (t < (s0 + span)[:, None]))[..., None], 0.0)
    x = x + args.noise * torch.randn(x.shape, device=dev, generator=gen)
    return x * m[..., None].float(), m


def shuffle_time(x, m, gen):
    B, T, C = x.shape
    idx = torch.rand(B, T, device=x.device, generator=gen).masked_fill(~m, 2.0).argsort(1)
    return torch.gather(x, 1, idx[..., None].expand(-1, -1, C)), m


# ---------------------------------------------------------------- train / predict
def nan_huber(pred, y):
    ok = torch.isfinite(y)
    return F.huber_loss(pred[ok], y[ok], delta=1.0)


def mean_pearson(p, y):
    rs = []
    for k in range(y.shape[1]):
        ok = np.isfinite(y[:, k]) & np.isfinite(p[:, k])
        if ok.sum() > 3 and np.std(p[ok, k]) > 0:
            rs.append(pearsonr(p[ok, k], y[ok, k])[0])
    return float(np.mean(rs)) if rs else -1.0


@torch.no_grad()
def predict(model, X, M, S, idx, bs=64, shuffle=False, gen=None):
    model.eval()
    out = {k: [] for k in ("pred", "visual", "length")}
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        x, m, s = X[b], M[b], S[b]
        if shuffle:
            x, m = shuffle_time(x, m, gen)
        o = model(x, m, s)
        for k in out:
            out[k].append(o[k].float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def build_model(arch, pre, n_static, n_out, cfg, dev):
    return TemporalScorer(pre["group_index"], n_static, n_out, arch=arch, **cfg).to(dev)


def fix_length_head(model, S, Z, tr_idx):
    """Least-squares fit of targets on the length input over this fold's training users, then frozen."""
    with torch.no_grad():
        A = torch.cat([S[tr_idx], torch.ones(len(tr_idx), 1, device=S.device)], 1).cpu().double()
        Zt = Z[tr_idx].cpu().double()
        W = torch.zeros(Z.shape[1], S.shape[1], dtype=torch.double)
        b = torch.zeros(Z.shape[1], dtype=torch.double)
        for k in range(Z.shape[1]):
            ok = torch.isfinite(Zt[:, k])
            sol = torch.linalg.lstsq(A[ok], Zt[ok, k:k + 1]).solution[:, 0]
            W[k], b[k] = sol[:-1], sol[-1]
        model.length_head.weight.copy_(W.float()); model.length_head.bias.copy_(b.float())
    model.length_head.requires_grad_(False)


def train_one(arch, tr_idx, va_idx, data, pre, args, seed, dev):
    X, M, S, Z = data
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    model = build_model(arch, pre, S.shape[1], Z.shape[1], args.model_cfg, dev)
    fix_length_head(model, S, Z, tr_idx)
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema), use_buffers=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.wd)
    spe = int(np.ceil(len(tr_idx) / args.batch))
    total, warm = spe * args.epochs, spe * args.warmup
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s, total) / total)))
    G = len(pre["group_index"])
    tr_t = torch.as_tensor(tr_idx, device=dev)
    zv = Z[torch.as_tensor(va_idx, device=dev)].cpu().numpy()
    best, best_state, best_ep, bad = -9.0, None, 0, 0
    for ep in range(args.epochs):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), device=dev, generator=gen)]
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            if len(b) < 4:
                continue
            x, m = augment(X[b], M[b], args, gen)
            keep = (torch.rand(len(b), G, device=dev, generator=gen) > args.group_drop).float()
            keep[keep.sum(1) == 0, 0] = 1.0
            loss = nan_huber(model(x, m, S[b], keep)["pred"], Z[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); ema.update_parameters(model)
        pv = predict(ema.module, X, M, S, va_idx)
        r = mean_pearson(pv["visual"], zv - pv["length"])   # beyond-length signal on inner held-out users
        if r > best + 1e-4:
            best, best_ep, bad = r, ep, 0
            best_state = {k: v.detach().clone() for k, v in ema.module.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    ema.module.load_state_dict(best_state)
    return ema.module, best, best_ep


# ---------------------------------------------------------------- metrics helpers
def r_(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return pearsonr(a[ok], b[ok])[0] if ok.sum() > 3 else np.nan


def partial_r(p, y, c):
    ok = np.isfinite(p) & np.isfinite(y)
    A = np.c_[np.ones(ok.sum()), c[ok]]
    res = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    return pearsonr(res(p[ok]), res(y[ok]))[0]


# ---------------------------------------------------------------- main
def main():
    args = get_args()
    dev = torch.device(args.device)
    args.out.mkdir(exist_ok=True); args.model_dir.mkdir(exist_ok=True)
    d = load_data(args.seq)
    args.fps = d["fps"]
    Xn, Mn, Sn, Z, pre = prepare(d)
    cfg_by_arch = {a: {**ARCH_DEFAULTS[a], **args.model_cfg} for a in args.archs}
    pre["arch_cfg"] = cfg_by_arch
    (args.model_dir / "preprocess.json").write_text(json.dumps(pre, indent=1))
    split, users, ids = d["split"], d["user_no"], d["ids"]
    tr_all = np.where(split == "train")[0]
    va_all, te_all = np.where(split == "val")[0], np.where(split == "test")[0]
    rest = np.where(split != "train")[0]
    T_ = lambda a: torch.as_tensor(a, device=dev)
    data = (T_(Xn), T_(Mn), T_(Sn), T_(Z))
    tnames = pre["targets"]; K = len(tnames)
    print(f"{args.seq.name}: {d['fps']:g} fps, T={Xn.shape[1]}, channels={Xn.shape[2]}, groups={len(pre['group_index'])}; "
          f"train/val/test={len(tr_all)}/{len(va_all)}/{len(te_all)}; device={dev}; outputs -> {args.out.name}/")

    folds = list(GroupKFold(args.folds).split(tr_all, groups=users[tr_all]))
    log_dur = d["static"][:, list(d["static_names"]).index("log_duration")]
    preds_by_arch = {}
    gen_eval = torch.Generator(device=dev).manual_seed(123)
    t_run = time.time()
    for arch in args.archs:
        (args.model_dir / arch).mkdir(exist_ok=True)
        n_params = count_params(TemporalScorer(pre["group_index"], Sn.shape[1], K, arch=arch, **args.model_cfg))
        print(f"\n=== {arch}  ({n_params / 1e3:.0f}k params, cfg {cfg_by_arch[arch]}) ===", flush=True)
        acc = {k: np.zeros((len(ids), K)) for k in ("pred", "visual", "length", "shuf")}
        cnt_tr = np.zeros(len(ids)); n_models = 0
        for seed in range(args.seeds):
            for f, (a, b) in enumerate(folds):
                path = args.model_dir / arch / f"f{f}_s{seed}.pt"
                tr_idx, in_va = tr_all[a], tr_all[b]
                t0 = time.time()
                if args.resume and path.exists():
                    ck = torch.load(path, map_location=dev, weights_only=False)
                    model = build_model(arch, pre, Sn.shape[1], K, ck.get("cfg", {}), dev)
                    model.load_state_dict(ck["state_dict"]); best, best_ep = ck["inner_val_r"], ck["best_epoch"]
                else:
                    model, best, best_ep = train_one(arch, tr_idx, in_va, data, pre, args, seed=1000 * seed + f, dev=dev)
                    torch.save(dict(state_dict=model.state_dict(), arch=arch, cfg=args.model_cfg, fold=f, seed=seed,
                                    best_epoch=best_ep, inner_val_r=best, n_static=Sn.shape[1], n_out=K,
                                    args={k: str(v) for k, v in vars(args).items()}), path)
                po = predict(model, *data[:3], in_va)
                pr = predict(model, *data[:3], rest)
                ps = predict(model, *data[:3], rest, shuffle=True, gen=gen_eval)
                for k in ("pred", "visual", "length"):
                    acc[k][in_va] += po[k]; acc[k][rest] += pr[k]
                acc["shuf"][rest] += ps["pred"]
                cnt_tr[in_va] += 1; n_models += 1
                print(f"  seed {seed} fold {f}: inner beyond-length r={best:.3f} (best epoch {best_ep}), "
                      f"{time.time() - t0:.0f}s  [total {(time.time() - t_run) / 60:.1f} min]", flush=True)
        P = {}
        for k in acc:
            v = acc[k].copy()
            v[tr_all] /= np.maximum(cnt_tr[tr_all], 1)[:, None]
            v[rest] /= n_models
            if k == "shuf":
                v[tr_all] = np.nan
            P[k] = v
        preds_by_arch[arch] = P

    if len(args.archs) > 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # 'shuf' is NaN on train rows by design
            preds_by_arch["ensemble"] = {k: np.nanmean([preds_by_arch[a][k] for a in args.archs], 0)
                                         for k in ("pred", "visual", "length", "shuf")}

    # ---- stacking with the v3 summary model: temporal VISUAL part + v3 predictions (v3 already includes length)
    if not args.no_stack and V3_PREDS.exists():
        v3 = pd.read_csv(V3_PREDS).set_index("id").reindex(ids)
        base = preds_by_arch["ensemble" if "ensemble" in preds_by_arch else args.archs[0]]["visual"]
        st = np.full((len(ids), K), np.nan)
        for k, t in enumerate(tnames):
            col = f"pred_{t}"
            if col not in v3:
                continue
            F_ = np.nan_to_num(np.c_[base[:, k], v3[col].values, v3["pred_composite"].values])
            y = Z[:, k]
            ok_tr = tr_all[np.isfinite(y[tr_all])]
            for a, b in GroupKFold(args.folds).split(ok_tr, groups=users[ok_tr]):
                st[ok_tr[b], k] = RidgeCV(alphas=np.logspace(-2, 3, 11)).fit(F_[ok_tr[a]], y[ok_tr[a]]).predict(F_[ok_tr[b]])
            st[rest, k] = RidgeCV(alphas=np.logspace(-2, 3, 11)).fit(F_[ok_tr], y[ok_tr]).predict(F_[rest])
        preds_by_arch["stacked_v3"] = {"pred": st}
    elif not args.no_stack:
        print(f"\n(no stacking: {V3_PREDS} not found - run train_v3.py first if you want it)")

    # ---- metrics + files
    Y = d["Y"]
    meta_cols = pd.DataFrame(dict(id=ids, file_name=d["file_name"], user_no=users, split=split))
    rows = []
    for name, P in preds_by_arch.items():
        out = meta_cols.copy()
        lab = P["pred"] * np.array(pre["y_std"]) + np.array(pre["y_mean"])
        for k, t in enumerate(tnames):
            out[f"pred_{t}"] = lab[:, k]
            if "visual" in P:
                out[f"pred_{t}__visual_part"] = P["visual"][:, k]
                out[f"pred_{t}__length_part"] = P["length"][:, k]
        out.to_csv(args.out / f"preds_temporal_{name}.csv", index=False)
        for k, t in enumerate(tnames[:-1]):
            y = Y[:, k]
            row = dict(model=name, target=t)
            for sname, idx in (("train_oof", tr_all), ("val", va_all), ("test", te_all)):
                row[f"{sname}_r"] = r_(P["pred"][idx, k], y[idx])
            row["val_beyond_length"] = partial_r(P["pred"][va_all, k], y[va_all], log_dur[va_all])
            row["test_beyond_length"] = partial_r(P["pred"][te_all, k], y[te_all], log_dur[te_all])
            if "visual" in P:
                row["test_visual_part_r"] = r_(P["visual"][te_all, k], y[te_all])
                row["test_shuffled_r"] = r_(P["shuf"][te_all, k], y[te_all])
                row["test_shuffled_beyond_length"] = partial_r(P["shuf"][te_all, k], y[te_all], log_dur[te_all])
            row["test_length_only_r"] = r_(-log_dur[te_all], y[te_all])
            rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"\nPearson r on the TEAM split (val = choose, test = report); run took {(time.time() - t_run) / 60:.1f} min")
    show = res.copy(); show["target"] = show.target.str.replace("_score", "")
    print(show.round(3).to_string(index=False))
    print("\nMean over targets:")
    print(res.groupby("model").mean(numeric_only=True).round(3).to_string())
    print(f"\nwrote {args.out.name}/preds_temporal_*.csv, summary.csv; models in {args.model_dir.name}/")
    print("Full report:  python evaluate_metrics.py --preds "
          + " ".join(f"{args.out.name}/preds_temporal_{n}.csv" for n in preds_by_arch)
          + f" --out {args.out.name}/evaluation_report.md")


if __name__ == "__main__":
    main()
