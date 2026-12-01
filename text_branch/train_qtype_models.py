"""Question-type models: does an answer that contains what its question type asks for score higher?

Inputs: answer_parts.parquet (run answer_parts.py first) and question_types.csv. Per response:
  part scores    max(whole-answer, best-sentence) NLI entailment for each checklist part of its
                 type; parts that do not apply to the type are 0
  coverage       mean part score over the parts its type needs
  n_present      share of needed parts with score > 0.5
  weakest_part   lowest part score among the needed parts
  qtype_*        one-hot question type

Models (Ridge; same participant-grouped folds, alpha search and winsorising as
train_text_baselines.py):
  qtype_coverage   log word count + coverage + n_present + weakest_part + qtype one-hot
  qtype_parts      log word count + every part score + qtype one-hot
  ling_qtype       the 11 linguistic features + coverage features + part scores + qtype one-hot

Also writes reports/qtype_diagnostics.md (train split only): Spearman of coverage and of each
part with the labels inside each question type, raw and holding word count fixed.

Validation only, like the other text models; analyze_text.py then compares them with word count.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold

from analyze_text import rank_partial
from answer_parts import CHECKLIST, load_qtypes
from text_common import OUT_DIR, SEED, TARGETS, cluster_bootstrap_ci, regression_metrics, write_json
from train_text_baselines import LING_COLS, N_FOLDS, fit_predict, select_alpha

PARTS = sorted({p for parts in CHECKLIST.values() for p in parts})
QTYPES = list(CHECKLIST)
COVER_COLS = ["coverage", "n_present", "weakest_part"]


def qtype_features(df: pd.DataFrame) -> pd.DataFrame:
    parts = pd.read_parquet(OUT_DIR / "features" / "answer_parts.parquet")
    parts["score"] = parts[["p_answer", "p_sent"]].max(axis=1)
    wide = parts.pivot(index="id", columns="part", values="score").reindex(columns=PARTS)
    agg = parts.groupby("id")["score"].agg(coverage="mean", n_present=lambda s: (s > 0.5).mean(),
                                           weakest_part="min")
    out = df[["id"]].join(wide.fillna(0.0), on="id").join(agg, on="id")
    q = df[["question_id"]].merge(load_qtypes(), on="question_id", how="left")["qtype"].to_numpy()
    for t in QTYPES:
        out[f"qtype_{t}"] = (q == t).astype(float)
    out["qtype"] = q
    assert out[COVER_COLS].notna().all().all(), "responses missing from answer_parts.parquet"
    return out


def diagnostics(df: pd.DataFrame, f: pd.DataFrame) -> str:
    d = pd.concat([df.reset_index(drop=True), f.drop(columns="id").reset_index(drop=True)], axis=1)
    d = d[(d["split"] == "train") & (d["empty_transcript"] == 0)]
    lines = ["# Question-type diagnostics (train, non-empty answers)", "",
             "Spearman of each measure with the label inside each question type. `| len` = partial "
             "Spearman holding log word count fixed. coverage = mean part score over the parts the type "
             "needs. Also shown: coverage vs word count.", ""]
    for y in TARGETS:
        lines += [f"## {y}", "", "| type | n | coverage | coverage \\| len | coverage ~ words | "
                  "parts (\\| len) |", "|---|---|---|---|---|---|"]
        for t in QTYPES:
            g = d[d["qtype"] == t]
            L = g["log_n_words"].to_numpy(float)
            parts = [p for p in CHECKLIST[t] if (g[p] > 0).any()]
            pp = ", ".join(f"{p} {rank_partial(g[y].to_numpy(float), g[p].to_numpy(float), [L]):+.2f}"
                           for p in parts)
            lines.append(f"| {t} | {len(g)} | {stats.spearmanr(g[y], g['coverage'])[0]:+.2f} | "
                         f"{rank_partial(g[y].to_numpy(float), g['coverage'].to_numpy(float), [L]):+.2f} | "
                         f"{stats.spearmanr(g['log_n_words'], g['coverage'])[0]:+.2f} | {pp} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    fdir, rdir, pdir = OUT_DIR / "features", OUT_DIR / "reports", OUT_DIR / "predictions"
    df = pd.read_parquet(fdir / "responses.parquet")
    f = qtype_features(df)
    (rdir / "qtype_diagnostics.md").write_text(diagnostics(df, f), encoding="utf-8")

    onehot = [f"qtype_{t}" for t in QTYPES]
    sets = {
        "qtype_coverage": ["log_n_words"] + COVER_COLS + onehot,
        "qtype_parts": ["log_n_words"] + PARTS + onehot,
        "ling_qtype": LING_COLS + COVER_COLS + PARTS + onehot,
    }
    X_all = pd.concat([df[LING_COLS].reset_index(drop=True), f.drop(columns=["id", "qtype"]).reset_index(drop=True)],
                      axis=1)
    tr = (df["split"] == "train").to_numpy()
    folds = list(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                 .split(np.zeros(tr.sum()), groups=df.loc[tr, "user_no"].to_numpy()))
    rows, chosen = [], {}
    for name, cols in sets.items():
        X = X_all[cols].to_numpy(float)
        preds = df[["id", "user_no", "question_id", "split"]].copy()
        for t in TARGETS:
            y = df[t].to_numpy(float)
            alpha, cv = select_alpha(X[tr], y[tr], folds, True)
            chosen[f"{name}/{t}"] = {"alpha": alpha, "cv_ccc": cv}
            p = np.empty(len(df))
            idx = np.flatnonzero(tr)
            for f_tr, f_va in folds:   # out-of-fold train predictions
                p[idx[f_va]] = fit_predict(X[tr][f_tr], y[tr][f_tr], X[tr][f_va], alpha, True)
            p[~tr] = fit_predict(X[tr], y[tr], X[~tr], alpha, True)
            preds[f"pred_{t}"] = p
            m = (df["split"] == "val").to_numpy()
            r = {"model": name, "target": t, "alpha": alpha, "cv_ccc_train": cv, **regression_metrics(y[m], p[m])}
            r["spearman_ci95"] = cluster_bootstrap_ci(y[m], p[m], df.loc[m, "user_no"], "spearman")
            rows.append(r)
        preds.to_parquet(pdir / f"{name}.parquet", index=False)
        print(f"done: {name}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(rdir / "qtype_models_val.csv", index=False)
    write_json(rdir / "qtype_models_config.json", {"feature_sets": sets, "chosen": chosen,
               "part_score": "max(p_answer, p_sent)", "nli_model": "see answer_parts.py DEFAULT_MODEL"})
    print(res[["model", "target", "spearman", "ccc", "r2"]].round(3).to_string(index=False))
    print((rdir / "qtype_diagnostics.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
