"""Does the final DeBERTa model (finetune_deberta-v3-base_v2) use relevance, coherence or word
order? Feed it altered validation answers and see whether its predictions move.

Conditions (each applied to every validation answer; the length input is unchanged because the
word count is unchanged):
  original          question + answer as trained
  wrong_question    the answer paired with a different question (another question id, drawn at
                    random from validation): tests relevance to the question
  no_question       empty question: does the question matter at all?
  shuffled_sents    sentence order randomly permuted (answers with 3+ sentences): coherence
  shuffled_words    all words randomly permuted: word order / grammar at all

Reported per condition and target (3 seeds averaged, as in the saved predictions):
  spearman_vs_label   Spearman with the true label (does performance drop?)
  rank_agreement      Spearman between original and altered predictions (1 = unchanged ranking)
  mean_shift_sd       mean |change| in prediction, in units of the label's SD
A model that checks relevance should drop clearly under wrong_question; one that uses coherence
should drop under shuffled_sents.

Usage: HF_HUB_OFFLINE=1 python text_branch/probe_deberta.py  ->  reports/deberta_probe.md
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import torch
from scipy import stats
from transformers import AutoTokenizer

from finetune_text import CrossEncoderRegressor, log_len, make_loader, predict
from text_common import OUT_DIR, SEED, TARGETS, load_splits

MODEL_DIR = OUT_DIR / "models" / "finetune_deberta-v3-base_v2"
_SENT = re.compile(r"(?<=[.!?])\s+")


def conditions(val: pd.DataFrame, rng: np.random.Generator) -> dict[str, tuple[list[str], list[str]]]:
    q, a = val["question"].tolist(), val["answer_text"].tolist()
    qids = val["question_id"].to_numpy()
    wrong = []
    for i in range(len(val)):
        cand = np.flatnonzero(qids != qids[i])
        wrong.append(q[rng.choice(cand)])

    def shuffle_sents(t):
        s = [x for x in _SENT.split(t) if x.strip()]
        if len(s) < 3:
            return t
        for _ in range(10):
            p = rng.permutation(len(s))
            if (p != np.arange(len(s))).any():
                break
        return " ".join(s[j] for j in p)

    def shuffle_words(t):
        w = t.split()
        return " ".join(w[j] for j in rng.permutation(len(w))) if len(w) > 1 else t

    return {"original": (q, a), "wrong_question": (wrong, a), "no_question": ([""] * len(q), a),
            "shuffled_sents": (q, [shuffle_sents(t) for t in a]),
            "shuffled_words": (q, [shuffle_words(t) for t in a])}


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    val = load_splits()["val"].reset_index(drop=True)
    conds = conditions(val, np.random.default_rng(SEED))
    n_sent = sum(len([x for x in _SENT.split(t) if x.strip()]) >= 3 for t in val["answer_text"])

    preds = {c: [] for c in conds}
    for sdir in sorted(MODEL_DIR.glob("seed*")):
        sc = json.loads((sdir / "scaling.json").read_text(encoding="utf-8"))
        tok = AutoTokenizer.from_pretrained(sc["base_model"])
        model = CrossEncoderRegressor(sc["base_model"], len(sc["targets"]), sc["length_input"]).to(device)
        model.load_state_dict(torch.load(sdir / "model.pt", map_location=device))
        mu, sd = np.array(sc["mean"]), np.array(sc["std"])
        for c, (q, a) in conds.items():
            L = (log_len(a) - sc["log_len_mean"]) / sc["log_len_std"]
            dl = make_loader(tok, q, a, np.zeros((len(a), len(mu)), np.float32), 32, False, sc["max_len"], L)
            preds[c].append(predict(model, dl, device) * sd + mu)
        del model
        torch.cuda.empty_cache()
        print(f"done: {sdir.name}", flush=True)
    names = sc["targets"]   # the model was trained on 4 outputs; only the text targets are reported
    P = {c: np.mean(v, 0) for c, v in preds.items()}

    saved = pd.read_parquet(OUT_DIR / "predictions" / "finetune_deberta-v3-base_v2.parquet")
    saved = saved[saved["split"] == "val"].set_index("id").loc[val["id"]]
    check = max(abs(stats.spearmanr(P["original"][:, names.index(t)], saved[f"pred_{t}"])[0] - 1) for t in TARGETS)

    rows = []
    for t in TARGETS:
        j = names.index(t)
        y = val[t].to_numpy(float)
        o = P["original"][:, j]
        for c in conds:
            p = P[c][:, j]
            rows.append({"target": t, "condition": c, "spearman_vs_label": stats.spearmanr(y, p)[0],
                         "rank_agreement": stats.spearmanr(o, p)[0],
                         "mean_shift_sd": float(np.mean(np.abs(p - o)) / y.std())})
    res = pd.DataFrame(rows)
    md = ["# What does the final DeBERTa model respond to? (validation, n=%d)" % len(val), "",
          f"3 seeds averaged. Sanity check: original-condition predictions match the saved ones "
          f"(max 1 - Spearman = {check:.4f}). Sentence shuffling changes the {n_sent} answers with 3+ sentences; "
          "the others are left as they are. rank_agreement = Spearman between original and altered "
          "predictions; mean_shift_sd = mean absolute change in units of the label SD.", ""]
    for t in TARGETS:
        md += [f"## {t}", "", "| condition | Spearman with label | rank agreement with original | mean shift (label SD) |",
               "|---|---|---|---|"]
        for r in res[res.target == t].itertuples():
            md.append(f"| {r.condition} | {r.spearman_vs_label:.3f} | {r.rank_agreement:.3f} | {r.mean_shift_sd:.3f} |")
        md.append("")
    out = OUT_DIR / "reports" / "deberta_probe.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
