"""Why do longer answers get lower scores? Two hypotheses, tested on the train split only.

H1 scripted answers: long answers were often prepared or generated (e.g. read from a screen),
   and raters who watched the video marked them down. Measures, all fixed before looking at labels:
     cliche_per100     written / LLM-style vocabulary per 100 words (CLICHES below)
     spoken_per100     markers of spontaneous speech in the Whisper transcript ("like", "so",
                       "yeah", "basically", ...) per 100 words
     filler_per100     verbatim um/uh rate (CrisperWhisper), a disfluency marker
     speech_rate       syllables per second (reading aloud tends to be fast)
     mean_word_chars   longer words = more written style
   If H1 holds, these relate to the label beyond length, and the length effect shrinks when they
   are held fixed.
H2 concise and complete: raters reward covering the needed parts without padding. Measures:
   parts per log word, and coverage within the shortest third of answers of each question type.

Writes outputs/text/reports/label_drivers.md. Nothing here is used for model selection.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import stats

from analyze_text import rank_partial
from answer_parts import load_qtypes
from text_common import OUT_DIR, TARGETS, _WORD

# Fixed in advance from common lists of "written / ChatGPT-style" words; not tuned on labels.
CLICHES = ["delve", "foster", "fostering", "embark", "embarking", "realm", "tapestry", "leverage",
           "leveraging", "crucial", "pivotal", "endeavor", "endeavour", "uncharted", "seamless",
           "seamlessly", "robust", "navigate", "navigating", "testament", "landscape", "furthermore",
           "moreover", "additionally", "invaluable", "thrive", "holistic", "synergy", "strive",
           "meaningful", "ensuring", "enhance", "enhancing", "dynamic", "innovative", "utmost",
           "commitment", "passionate", "valuable insights", "ever-evolving", "cutting-edge",
           "in conclusion", "overall", "proactive", "proactively", "collaborative", "fulfillment"]
SPOKEN = ["like", "so", "yeah", "basically", "actually", "okay", "ok", "you know", "kind of",
          "i mean", "and all", "stuff", "right"]


def rate(text: str, phrases: list[str]) -> float:
    low = text.lower()
    n = len(_WORD.findall(low))
    if not n:
        return np.nan
    return 100 * sum(len(re.findall(rf"\b{re.escape(p)}\b", low)) for p in phrases) / n


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "features" / "responses.parquet").merge(load_qtypes(), on="question_id")
    ev = pd.read_parquet(OUT_DIR / "evidence" / "evidence_measures.parquet")[
        ["id", "filler_per100", "speech_rate_syl_s", "part_coverage", "n_missing_parts"]]
    parts = pd.read_parquet(OUT_DIR / "features" / "answer_parts.parquet")
    parts["present"] = parts[["p_answer", "p_sent"]].max(axis=1) > 0.5
    n_present = parts.groupby("id")["present"].sum().rename("n_parts_present")
    df = df.merge(ev, on="id").join(n_present, on="id")
    df["cliche_per100"] = df["answer_text"].map(lambda t: rate(t, CLICHES))
    df["spoken_per100"] = df["answer_text"].map(lambda t: rate(t, SPOKEN))
    df["parts_per_logword"] = df["n_parts_present"] / df["log_n_words"]
    t = df[(df["split"] == "train") & (df["n_words"] >= 10)].copy()

    L = lambda d: d["log_n_words"].to_numpy(float)
    h1 = ["cliche_per100", "spoken_per100", "filler_per100", "speech_rate_syl_s", "mean_word_chars"]
    md = ["# What drives the length effect? (train, answers with 10+ words)", "",
          f"n = {len(t)}. Spearman with the label; `| len` = partial Spearman holding log word count fixed.", "",
          "## H1: scripted answers", "",
          "Correlation of each measure with answer length, and with the labels.", "",
          "| measure | ~ words | " + " | ".join(f"{y} | {y} \\| len" for y in TARGETS) + " |",
          "|---|---|" + "---|---|" * len(TARGETS)]
    for m in h1:
        d = t[[m, "log_n_words", *TARGETS]].dropna()
        cells = [f"{stats.spearmanr(d[m], d['log_n_words'])[0]:+.2f}"]
        for y in TARGETS:
            cells += [f"{stats.spearmanr(d[m], d[y])[0]:+.2f}",
                      f"{rank_partial(d[y].to_numpy(float), d[m].to_numpy(float), [L(d)]):+.2f}"]
        md.append(f"| {m} | " + " | ".join(cells) + " |")

    d = t[["log_n_words", *h1, *TARGETS]].dropna()
    md += ["", "Length effect before and after holding all H1 measures fixed (if H1 explains the "
           "length effect, the second column moves towards 0):", "",
           "| label | words | words \\| H1 measures |", "|---|---|---|"]
    for y in TARGETS:
        md.append(f"| {y} | {stats.spearmanr(d['log_n_words'], d[y])[0]:+.2f} | "
                  f"{rank_partial(d[y].to_numpy(float), L(d), [d[m].to_numpy(float) for m in h1]):+.2f} |")

    md += ["", "## H2: concise and complete", "",
           "| measure | " + " | ".join(f"{y} | {y} \\| len" for y in TARGETS) + " |",
           "|---|" + "---|---|" * len(TARGETS)]
    d = t[["parts_per_logword", "log_n_words", *TARGETS]].dropna()
    cells = []
    for y in TARGETS:
        cells += [f"{stats.spearmanr(d['parts_per_logword'], d[y])[0]:+.2f}",
                  f"{rank_partial(d[y].to_numpy(float), d['parts_per_logword'].to_numpy(float), [L(d)]):+.2f}"]
    md.append("| parts present per log word | " + " | ".join(cells) + " |")
    t["short"] = t.groupby("qtype")["n_words"].transform(lambda s: s <= s.quantile(1 / 3))
    s = t[t["short"]]
    md += ["", f"Coverage within the shortest third of answers of each type (n = {len(s)}):", "",
           "| label | coverage | coverage \\| len |", "|---|---|---|"]
    for y in TARGETS:
        md.append(f"| {y} | {stats.spearmanr(s['part_coverage'], s[y])[0]:+.2f} | "
                  f"{rank_partial(s[y].to_numpy(float), s['part_coverage'].to_numpy(float), [L(s)]):+.2f} |")
    out = OUT_DIR / "reports" / "label_drivers.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
