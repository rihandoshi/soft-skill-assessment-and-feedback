"""Find which parts of a good answer each response contains, with a local zero-shot NLI model.

Each question has one type (question_types.csv). Each type has a short checklist of what a good
answer contains (CHECKLIST below). For every response and every checklist part, an NLI model
scores "does the answer entail <part hypothesis>?". Two scores are kept:
  p_answer   premise = the whole answer
  p_sent     premise = each sentence; the maximum over sentences, plus that sentence's text
             (best_sentence), which is the evidence shown in feedback
Nothing here sees a label. The scores become features in train_qtype_models.py and evidence
in evidence.py.

Usage (from the project root):
  python text_branch/answer_parts.py                       # all responses, default model
  python text_branch/answer_parts.py --ids pilot.csv --out pilot_parts.parquet   # a subset

Writes outputs/text/features/answer_parts.parquet (long format: id, qtype, part, p_answer,
p_sent, best_sentence) unless --out is given.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from text_common import OUT_DIR

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

# What a good answer to each question type contains. The hypotheses are phrased about the
# speaker so the NLI model judges content, not style. {question} is filled in per response.
# "Gives a direct answer" (motivation, personal) was tried as 'The speaker answers the question
# "<question>"' and dropped on 1 Dec 2026: the NLI model scored plainly valid answers near 0
# ("No, I will not." to the lottery question), so whether an answer is on topic is not checked here.
CHECKLIST: dict[str, dict[str, str]] = {
    "intro": {
        "background": "The speaker says what they study, where they study or where they come from.",
        "skills_experience": "The speaker mentions their skills, projects, internships or experience.",
        "goals": "The speaker says what they want to do in the future.",
    },
    "past_example": {
        "specific_event": "The speaker describes one particular event that happened to them in the past.",
        "own_action": "The speaker describes what they themselves did in that situation.",
        "result": "The speaker says how the situation turned out.",
        "learning": "The speaker says what they learned or would do differently.",
    },
    "self_assess": {
        "claim": "The speaker makes a clear statement about their own qualities.",
        "evidence": "The speaker gives a concrete example or fact that supports what they say about themselves.",
        "improvement": "The speaker explains how they are working on a weakness.",   # weakness questions only
    },
    "work_style": {
        "method": "The speaker describes concrete steps they take.",
        "example": "The speaker describes a real situation from their past.",
    },
    "motivation": {
        "reason": "The speaker explains why.",
        "link_to_work": "The speaker connects their answer to work or a career.",
    },
    "personal": {
        "reason": "The speaker explains why.",
        "reflection": "The speaker says how this affects them or what they do about it.",
    },
}
WEAKNESS_QIDS = {"2", "72"}   # "strengths and weaknesses", "weaknesses": the only ones needing improvement

_SENT = re.compile(r"(?<=[.!?])\s+")


def parts_for(qtype: str, question_id: str) -> dict[str, str]:
    parts = dict(CHECKLIST[qtype])
    if qtype == "self_assess" and question_id not in WEAKNESS_QIDS:
        parts.pop("improvement")
    return parts


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text or "") if len(s.strip().split()) >= 3]


def load_qtypes() -> pd.DataFrame:
    return pd.read_csv(HERE / "question_types.csv", dtype={"question_id": str})[["question_id", "qtype"]]


class NLI:
    def __init__(self, name: str, device: str):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        if device == "cuda":
            self.model.half()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.ent = labels["entailment"]
        self.device = device

    @torch.no_grad()
    def entail(self, premises: list[str], hyps: list[str], bs: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(premises), bs):
            enc = self.tok(premises[i:i + bs], hyps[i:i + bs], truncation="only_first", max_length=384,
                           padding=True, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits.float()
            out.append(torch.softmax(logits, -1)[:, self.ent].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


def score(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """df needs id, question_id, question, qtype, answer_text."""
    nli = NLI(model_name, "cuda" if torch.cuda.is_available() else "cpu")
    rows, prem_a, hyp_a, prem_s, hyp_s, owner = [], [], [], [], [], []
    for r in df.itertuples(index=False):
        sents = sentences(r.answer_text)
        for part, h in parts_for(r.qtype, r.question_id).items():
            h = h.format(question=r.question)
            k = len(rows)
            rows.append({"id": r.id, "qtype": r.qtype, "part": part, "sents": sents})
            if r.answer_text.strip():
                prem_a.append(r.answer_text); hyp_a.append(h)
                owner.append(k)
            for s in sents:
                prem_s.append(s); hyp_s.append(h)
    pa = nli.entail(prem_a, hyp_a)
    ps = nli.entail(prem_s, hyp_s)

    p_answer = np.zeros(len(rows))
    p_answer[owner] = pa
    out, j = [], 0
    for k, r in enumerate(rows):
        n = len(r["sents"])
        sp = ps[j:j + n]
        j += n
        best = int(np.argmax(sp)) if n else -1
        out.append({"id": r["id"], "qtype": r["qtype"], "part": r["part"], "p_answer": float(p_answer[k]),
                    "p_sent": float(sp[best]) if n else 0.0,
                    "best_sentence": r["sents"][best] if n else ""})
    return pd.DataFrame(out)


def check_pilot(parts: pd.DataFrame, path: Path) -> str:
    """Agreement of the NLI scores with the hand-labelled pilot (60 train answers, 10 per type,
    labelled by Claude on 1 Dec 2026; worth a human spot-check). score = max(p_answer, p_sent)."""
    from sklearn.metrics import roc_auc_score
    lab = pd.read_csv(path, dtype={"id": str}).merge(parts, on=["id", "part"], how="inner")
    lab["score"] = lab[["p_answer", "p_sent"]].max(axis=1)
    lines = ["# Answer-part detection vs hand labels (pilot)", "",
             f"{lab['id'].nunique()} train answers, {len(lab)} (answer, part) pairs. score = max(whole-answer, "
             "best-sentence) entailment probability. AUC is blank when a part has only one label value. "
             "Parts with under 5 positives or negatives are too small to judge.", "",
             "| part | n | present | AUC | accuracy at 0.5 |", "|---|---|---|---|---|"]
    for part, g in list(lab.groupby("part")) + [("ALL", lab)]:
        auc = roc_auc_score(g["label"], g["score"]) if g["label"].nunique() > 1 else np.nan
        acc = ((g["score"] > 0.5) == g["label"]).mean()
        lines.append(f"| {part} | {len(g)} | {int(g['label'].sum())} | "
                     f"{'' if np.isnan(auc) else f'{auc:.2f}'} | {acc:.2f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--ids", help="CSV with an id column: score only these responses")
    ap.add_argument("--out", help="output parquet (default outputs/text/features/answer_parts.parquet)")
    ap.add_argument("--check", action="store_true",
                    help="only rewrite the pilot agreement report from the saved scores")
    args = ap.parse_args()
    pilot = HERE / "answer_parts_pilot.csv"
    report = OUT_DIR / "reports" / "answer_parts_pilot.md"
    if args.check:
        report.write_text(check_pilot(pd.read_parquet(OUT_DIR / "features" / "answer_parts.parquet"), pilot),
                          encoding="utf-8")
        print(report.read_text(encoding="utf-8"))
        return

    df = pd.read_parquet(OUT_DIR / "features" / "responses.parquet")
    df = df.merge(load_qtypes(), on="question_id", how="left")
    assert df["qtype"].notna().all(), "question without a type in question_types.csv"
    if args.ids:
        keep = pd.read_csv(args.ids, dtype={"id": str})["id"]
        df = df[df["id"].isin(keep)]
    res = score(df, args.model)
    out = Path(args.out) if args.out else OUT_DIR / "features" / "answer_parts.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out, index=False)
    print(f"scored {df['id'].nunique()} responses, {len(res)} (response, part) pairs -> {out}")
    if not args.out and pilot.exists():
        report.write_text(check_pilot(res, pilot), encoding="utf-8")
        print(f"pilot agreement -> {report}")


if __name__ == "__main__":
    main()
