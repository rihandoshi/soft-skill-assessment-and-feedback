"""External check of the feedback measures on the MIT Interview Dataset (Naim et al.).

RecruitView's labels do not rate fillers or other delivery cues. The MIT dataset does: 138 mock
interviews (69 MIT undergraduates, each interviewed before and after coaching), rated per whole
interview by Mechanical Turk workers on NoFillers, StructuredAnswers, Authentic, Focused, Overall,
RecommendHiring and more (aggregated "AGGR" rating). Its human transcripts keep um / uh.

This script computes the text branch's evidence measures from the interviewee's turns and checks
whether they agree with those human ratings. It does not train anything; MIT is used only to
validate measures that are shown as feedback evidence.

Data rules (dataset terms): research use only; never commit or share the data, the transcripts, or
anything that identifies a participant. Only aggregate correlations are written.

Usage: python text_branch/mit_check.py  ->  outputs/text/reports/mit_check.md
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import stats

from analyze_text import rank_partial
from evidence import SELF_CORRECTION, VAGUE
from label_drivers import CLICHES, SPOKEN
from text_common import FP_PLUR, FP_SING, HEDGES, OUT_DIR, ROOT, SEED, _WORD, linguistic_features

MIT = ROOT / "MIT_INTERVIEW_DATASET" / "MIT_INTERVIEW_DATASET" / "Labels"
FILLERS = {"um", "umm", "uhm", "uh", "uhh", "ah", "er", "erm", "hmm", "mm", "eh"}
RATINGS = ["Overall", "RecommendHiring", "NoFillers", "StructuredAnswers", "Focused", "Authentic",
           "Calm", "SpeakingRate"]


def per100(text: str, phrases: list[str], n: int) -> float:
    low = text.lower()
    return 100 * sum(len(re.findall(rf"\b{re.escape(p)}\b", low)) for p in phrases) / n if n else np.nan


def measures(turns: str) -> dict[str, float]:
    ans = " ".join(t.split(":", 1)[1] for t in turns.split("|") if t.startswith("Interviewee:"))
    toks = _WORD.findall(ans.lower())
    content = [t for t in toks if t not in FILLERS]
    n = len(content)
    clean = " ".join(content)
    ling = linguistic_features(clean)
    n_i, n_w = sum(t in FP_SING for t in content), sum(t in FP_PLUR for t in content)
    return {
        "log_n_words": np.log1p(n),
        "filler_per100": 100 * (len(toks) - n) / len(toks) if toks else np.nan,
        "repetition_per100": 100 * sum(a == b for a, b in zip(content, content[1:])) / n if n else np.nan,
        "self_correction_per100": per100(clean, SELF_CORRECTION, n),
        "hedge_per100": per100(clean, HEDGES, n),
        "vague_per100": per100(clean, VAGUE, n),
        "spoken_per100": per100(clean, SPOKEN, n),
        "cliche_per100": per100(clean, CLICHES, n),
        "number_per100": ling["number_per100"],
        "connective_per100": ling["connective_per100"],
        "mean_word_chars": ling["mean_word_chars"],
        "mattr_50": ling["mattr_50"],
        "we_share": n_w / (n_i + n_w) if (n_i + n_w) else np.nan,
    }


def boot_ci(x, y, groups, ctrl=None, n_boot=2000):
    """95% CI of (partial) Spearman, resampling participants (each has two interviews)."""
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n_boot):
        k = np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq))])
        vals.append(rank_partial(y[k], x[k], [ctrl[k]]) if ctrl is not None else stats.spearmanr(x[k], y[k])[0])
    return np.nanpercentile(vals, [2.5, 97.5])


def main() -> None:
    tr = pd.read_csv(MIT / "interview_transcripts_by_turkers.csv", header=None, names=["pid", "text"])
    sc = pd.read_csv(MIT / "turker_scores_full_interview.csv")
    sc = sc[sc["Worker"] == "AGGR"].rename(columns={"Participant": "pid"})
    df = pd.DataFrame([{"pid": p, **measures(t)} for p, t in zip(tr["pid"], tr["text"])]).merge(sc, on="pid")
    df["person"] = df["pid"].str.replace("pp", "p", regex=False)
    g = df["person"].to_numpy()
    meas = [c for c in measures("Interviewee: a").keys() if c != "log_n_words"] + ["log_n_words"]

    md = ["# Feedback measures vs human ratings (MIT Interview Dataset)", "",
          f"{len(df)} interviews, {df['person'].nunique()} participants. Spearman of each measure (interviewee "
          "turns, human transcripts) with the aggregated Mechanical Turk rating; 95% CI from resampling "
          "participants. **Bold** = CI excludes 0. Higher rating = better (NoFillers high = few fillers).", ""]
    for block, ctrl in (("Raw", None), ("Holding log word count fixed", df["log_n_words"].to_numpy(float))):
        md += [f"## {block}", "", "| measure | " + " | ".join(RATINGS) + " |", "|---|" + "---|" * len(RATINGS)]
        for m in meas:
            if ctrl is not None and m == "log_n_words":
                continue
            cells = []
            for r in RATINGS:
                x, y = df[m].to_numpy(float), df[r].to_numpy(float)
                v = (rank_partial(y, x, [ctrl]) if ctrl is not None else stats.spearmanr(x, y)[0])
                lo, hi = boot_ci(x, y, g, ctrl)
                s = f"{v:+.2f}"
                cells.append(f"**{s}**" if lo > 0 or hi < 0 else s)
            md.append(f"| {m} | " + " | ".join(cells) + " |")
        md.append("")
    out = OUT_DIR / "reports" / "mit_check.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
