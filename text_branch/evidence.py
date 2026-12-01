"""Soft-skill evidence per response, for feedback. Not a score model.

RecruitView's annotators did not rate fillers and similar cues (our measured train correlation
of filler rate with every label is about 0), but interviewers notice them. This script collects
them per answer, with timestamps where the verbatim transcript has them, so feedback can point at
concrete moments. It also checks, on train only, which measures the labels actually track, and
reports that next to each one. Feedback must not present a cue the labels do not track as a
reason for a score.

Evidence per response (outputs/text/evidence/evidence.jsonl, one JSON object per line):
  delivery (verbatim CrisperWhisper words; timestamps in seconds)
    fillers            um / uh / erm ...
    repetitions        the same word twice in a row ("I I think")
    cut_off_words      words broken off mid-way ("th-")
    self_corrections   "I mean", "sorry", "let me rephrase", ...
    speech_rate        syllables per second, with slow / typical / fast against train 10th / 90th pct
  wording (Whisper-large-v3 transcript)
    hedges             "I think", "maybe", ... (lexicon in text_common)
    vague_phrases      "and all", "stuff like that", "etc", ...
    numbers            numbers and quantities: concrete detail
    ownership          "I" vs "we" words: whose actions the answer describes
  content (answer_parts.py)
    answer_parts       each checklist part of the question type: score, present (> 0.5), the best
                       matching sentence; missing parts are the feedback
    length             word count and its percentile among train answers of the same question type
  flags                empty, very_short (< 10 words), asr_artifact (the whole transcript is a
                       known Whisper hallucination such as "Thanks for watching!"; speakers who
                       really say it at the end of an answer are not flagged)

Also writes reports/evidence_label_check.md: train Spearman of each measure with each text label,
raw and holding log word count fixed.

Run after delivery_features.py (all steps) and answer_parts.py.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from scipy import stats

from analyze_text import rank_partial
from answer_parts import load_qtypes, parts_for
from delivery_features import EVENT_RE, FILLER_RE
from text_common import FP_PLUR, FP_SING, HEDGES, OUT_DIR, TARGETS, _ONE, _WORD, NUMBER_WORDS

VERBATIM_DIR = OUT_DIR / "verbatim"
DELIVERY_DIR = OUT_DIR / "delivery"
VAGUE = ["and all", "and stuff", "stuff like that", "things like that", "something like that",
         "and everything", "and so on", "etc", "et cetera", "or something", "kind of thing", "blah"]
SELF_CORRECTION = ["i mean", "sorry", "let me rephrase", "what i meant", "i meant", "let me correct",
                   "rather", "no wait"]
ASR_ARTIFACTS = ["thanks for watching", "thank you for watching", "subscribe", "like and subscribe"]
_NUM = re.compile(r"\b\d+(?:\.\d+)?%?|\b(?:" + "|".join(NUMBER_WORDS) + r")\b")


def find_phrases(text: str, phrases: list[str]) -> list[str]:
    low = text.lower()
    return [m.group(0) for p in phrases for m in re.finditer(rf"\b{re.escape(p)}\b", low)]


def verbatim_events(words: list[dict]) -> dict[str, list[dict]]:
    """Fillers, repetitions, cut-off words and self-corrections with start times."""
    toks = [w for w in words if str(w.get("text", "")).strip()
            and (FILLER_RE.match(str(w["text"])) or not EVENT_RE.match(str(w["text"]).strip()))]
    ev = {"fillers": [], "repetitions": [], "cut_off_words": [], "self_corrections": []}
    content = []   # (normalised word, start) without fillers
    for w in toks:
        raw = str(w["text"]).strip()
        if FILLER_RE.match(raw):
            ev["fillers"].append({"term": raw, "start": w.get("start")})
            continue
        if raw.endswith("-"):
            ev["cut_off_words"].append({"term": raw, "start": w.get("start")})
        norm = re.sub(r"[^\w']", "", raw.lower())
        if norm:
            content.append((norm, w.get("start")))
    for (a, _), (b, t) in zip(content, content[1:]):
        if a == b:
            ev["repetitions"].append({"term": f"{a} {b}", "start": t})
    seq = [c[0] for c in content]
    for phrase in SELF_CORRECTION:
        ph = phrase.split()
        for i in range(len(seq) - len(ph) + 1):
            if seq[i:i + len(ph)] == ph:
                ev["self_corrections"].append({"term": phrase, "start": content[i][1]})
    ev["n_verbatim_words"] = len(content) + len(ev["fillers"])
    return ev


def build() -> tuple[list[dict], pd.DataFrame]:
    df = pd.read_parquet(OUT_DIR / "features" / "responses.parquet").merge(load_qtypes(), on="question_id")
    syl = pd.read_parquet(DELIVERY_DIR / "syllables.parquet").set_index("id")
    parts = pd.read_parquet(OUT_DIR / "features" / "answer_parts.parquet")
    parts["score"] = parts[["p_answer", "p_sent"]].max(axis=1)
    parts_by_id = {i: g for i, g in parts.groupby("id")}

    tr = df["split"] == "train"
    rate = syl["speech_rate_syl_s"].reindex(df["id"]).to_numpy(float)
    rate_lo, rate_hi = np.nanpercentile(rate[tr.to_numpy()], [10, 90])
    len_ref = {t: np.sort(g["n_words"].to_numpy(float)) for t, g in df[tr].groupby("qtype")}

    records, scalars = [], []
    for r, sr in zip(df.itertuples(index=False), rate):
        text = r.answer_text or ""
        toks = _WORD.findall(text.lower())
        n = len(toks)
        vp = VERBATIM_DIR / f"{r.id}.json"
        verb = verbatim_events(json.loads(vp.read_text(encoding="utf-8")).get("words", [])) if vp.exists() else None
        nv = (verb or {}).get("n_verbatim_words", 0)
        g = parts_by_id.get(r.id)
        needed = parts_for(r.qtype, r.question_id)
        ap = [{"part": p, "score": round(float(s), 3), "present": bool(s > 0.5), "best_sentence": b}
              for p, s, b in zip(g["part"], g["score"], g["best_sentence"]) if p in needed] if g is not None else []
        ref = len_ref[r.qtype]
        n_i, n_w = sum(t in FP_SING for t in toks), sum(t in FP_PLUR for t in toks)
        rec = {
            "id": r.id, "split": r.split, "qtype": r.qtype, "question": r.question,
            "delivery": None if verb is None else {
                **{k: verb[k] for k in ("fillers", "repetitions", "cut_off_words", "self_corrections")},
                "speech_rate": None if not np.isfinite(sr) else {
                    "syllables_per_s": round(float(sr), 2),
                    "band": "slow" if sr < rate_lo else "fast" if sr > rate_hi else "typical"}},
            "wording": {
                "hedges": find_phrases(text, HEDGES),
                "vague_phrases": find_phrases(text, VAGUE),
                "numbers": _NUM.findall(text.lower()) + _ONE.findall(text.lower()),
                "ownership": {"i_words": n_i, "we_words": n_w},
            },
            "content": {
                "answer_parts": ap,
                "missing_parts": [a["part"] for a in ap if not a["present"]],
                "length": {"words": n, "pct_in_type": round(float(np.searchsorted(ref, n, "right") / len(ref)), 2)},
            },
            "flags": {
                "empty": n == 0, "very_short": 0 < n < 10,
                "asr_artifact": bool(find_phrases(text, ASR_ARTIFACTS)) and n <= 6,
            },
        }
        records.append(rec)
        per = lambda k, d: 100 * k / d if d else np.nan
        scalars.append({
            "id": r.id, "split": r.split, **{t: getattr(r, t) for t in TARGETS}, "log_n_words": np.log1p(n),
            "filler_per100": per(len(verb["fillers"]), nv) if verb else np.nan,
            "repetition_per100": per(len(verb["repetitions"]), nv) if verb else np.nan,
            "cut_off_per100": per(len(verb["cut_off_words"]), nv) if verb else np.nan,
            "self_correction_per100": per(len(verb["self_corrections"]), nv) if verb else np.nan,
            "speech_rate_syl_s": sr,
            "hedge_per100": per(len(rec["wording"]["hedges"]), n),
            "vague_per100": per(len(rec["wording"]["vague_phrases"]), n),
            "number_per100": per(len(rec["wording"]["numbers"]), n),
            "we_share": n_w / (n_i + n_w) if (n_i + n_w) else np.nan,
            "part_coverage": float(np.mean([a["score"] for a in ap])) if ap else np.nan,
            "n_missing_parts": len(rec["content"]["missing_parts"]),
        })
    return records, pd.DataFrame(scalars)


def label_check(s: pd.DataFrame) -> str:
    t = s[s["split"] == "train"]
    measures = [c for c in s.columns if c not in ("id", "split", "log_n_words", *TARGETS)]
    lines = ["# Do the labels track each evidence measure? (train)", "",
             "Spearman with the label; `| len` holds log word count fixed. |values| under about 0.10 mean "
             "the annotators' scores do not reflect the measure. Such measures stay useful as feedback "
             "evidence, but must not be presented as reasons for the score.", "",
             "| measure | n | " + " | ".join(f"{y} | {y} \\| len" for y in TARGETS) + " |",
             "|---|---|" + "---|---|" * len(TARGETS)]
    for m in measures:
        d = t[[m, "log_n_words", *TARGETS]].dropna()
        cells = []
        for y in TARGETS:
            cells += [f"{stats.spearmanr(d[m], d[y])[0]:+.2f}",
                      f"{rank_partial(d[y].to_numpy(float), d[m].to_numpy(float), [d['log_n_words'].to_numpy(float)]):+.2f}"]
        lines.append(f"| {m} | {len(d)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    records, scalars = build()
    out = OUT_DIR / "evidence"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "evidence.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
    scalars.to_parquet(out / "evidence_measures.parquet", index=False)
    rep = label_check(scalars)
    (OUT_DIR / "reports" / "evidence_label_check.md").write_text(rep, encoding="utf-8")
    flags = pd.DataFrame([r["flags"] for r in records]).sum()
    print(f"wrote {len(records)} evidence records to {out / 'evidence.jsonl'}\nflags:\n{flags.to_string()}\n")
    print(rep)


if __name__ == "__main__":
    main()
