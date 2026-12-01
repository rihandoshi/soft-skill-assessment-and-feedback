# RecruitView text branch

The text branch does two jobs from the **question + answer transcript** of each RecruitView response:

1. **Scoring.** It predicts the annotators' `answer_score` and `overall_performance`, and hands those predictions
   and interpretable text features to fusion.
2. **Feedback evidence.** It records, per answer, what an interviewer would notice: which parts of a good answer
   are present or missing, fillers, self-corrections, hedging, vague wording and so on, with the sentence or the
   second where each one occurs.

Predictions are model estimates of annotator ratings, not measurements of a person.

## Targets

| Label (RecruitView column) | Predicted by text? |
|---|---|
| `answer_score` | **Yes**, the primary text target |
| `overall_performance` | **Yes**: the content of the answer is part of overall performance |
| `confidence_score` | No (since 1 Dec 2026): left to audio and video |
| `speaking_skills` | No (since 1 Dec 2026): left to audio and video |

A transcript cannot show how confident someone sounds or how well they speak. Text used to score as well on
those two labels only because the labels are strongly correlated (Spearman 0.73–0.85 on train, one overall
impression) and all of them follow answer length. In fusion, text still informs every label through its two
predictions. Dropping the two targets cost fusion nothing (see `fusion/RESULTS.md`).

`text_common.LABELS` lists all four labels, for loading and fusion. `text_common.TARGETS` lists the two that
text predicts. `facial_expression`, `interview_score` and the Big Five traits are not used.

## Inputs and data rules

- The split comes from the shared participant-level files in `split_dataset/` (train 1394 / val 319 / test 298
  responses; 231 / 49 / 51 participants). `load_splits()` asserts there is no participant overlap and no duplicate IDs.
- Model input is the question plus the Whisper-large-v3 transcript with timestamps removed.
- **`gemini_summary` is never used.** An LLM wrote it after watching the video, and it discusses traits, so it
  would leak label information.
- Model selection uses validation only. The test split was run once (21 Oct 2026) for the final model.
- The **MIT Interview Dataset** (`MIT_INTERVIEW_DATASET/`, git-ignored) is used only to check feedback measures
  against human ratings, never for training. Its terms allow research use only and forbid sharing the data.

## Run (from the project root)

```bash
# scoring models
python text_branch/build_text_features.py      # features + answer embeddings (~1 min)
python text_branch/train_text_baselines.py     # baselines + Ridge models, CPU (~5 min)
HF_HUB_OFFLINE=1 python text_branch/finetune_text.py --loss mse_ccc --length-input --full-train --oof --tag v2
                                               # final DeBERTa model + out-of-fold train preds (~1-2 h, GPU)
HF_HUB_OFFLINE=1 python text_branch/answer_parts.py    # answer-part scores, local NLI (~5 min, GPU)
python text_branch/train_qtype_models.py       # question-type models
python text_branch/summarize_results.py        # validation table
python text_branch/analyze_text.py             # paired tests vs word count, beyond-length signal

# checks and feedback evidence
HF_HUB_OFFLINE=1 python text_branch/probe_deberta.py   # what the DeBERTa model responds to
python text_branch/label_drivers.py            # why longer answers score lower
python text_branch/evidence.py                 # per-answer soft-skill evidence (needs the delivery steps below)
python text_branch/mit_check.py                # evidence measures vs MIT human ratings
```

Dependencies: see `requirements.txt`. With transformers>=5 the DeBERTa encoder must be loaded in fp32; this is
already handled in `finetune_text.py`, because fp16 weights make training diverge to NaN.

## Scoring models

| Model | Input | Learner |
|---|---|---|
| `mean` | none | training-set mean (floor) |
| `question_mean` | question id | training mean of that question |
| `length_only` | log word count | Ridge |
| `duration_only` | log clip seconds (diagnostic only; timing belongs to audio) | Ridge |
| `linguistic` | 11 interpretable features (below) | Ridge |
| `embedding` | all-mpnet-base-v2 answer embedding | Ridge |
| `embedding_ling` | linguistic features + answer embedding reduced to 32 principal components | Ridge |
| `qtype_coverage` / `qtype_parts` / `ling_qtype` | question-type answer-part scores (below) | Ridge |
| `finetune_deberta-v3-base_v2` | "question [SEP] answer" + log word count | fine-tuned DeBERTa-v3-base, 3-seed mean (**final model**) |

- **Ridge:** one model per target. Alpha is chosen by participant-grouped 5-fold cross-validation on train
  (criterion: CCC). Training labels are winsorised at the train 1st/99th percentile; evaluation uses raw labels.
- **DeBERTa v2:** MSE + 0.5 × CCC loss, the standardised log word count concatenated to the pooled vector,
  each seed retrained on all of train for the best epoch of the seed-averaged selection curve, and out-of-fold
  train predictions for fusion. It was trained with 4 outputs (the 4 labels, before 1 Dec); only its
  `answer_score` and `overall_performance` outputs are used.
- **Linguistic features** (observable wording, not internal states): log word count, sentence count, mean
  sentence length, mean word length, vocabulary variety (MATTR-50), hedges, connectives and numbers per 100 words,
  "I"- and "we"-words per 100 words, and an empty-transcript flag.
- **Removed on 21 Nov / 1 Dec 2026:** keyword overlap with the question and question-answer embedding cosine
  (they measured topic overlap, which says nothing about whether an HR answer gives what the question asks for),
  and the question's embedding (it only identifies the question, and `question_mean` shows that does not help).

## Validation results (n = 319 responses, 49 participants)

Spearman with 95% CI from resampling participants. Full tables: `outputs/text/reports/summary_val.md` and
`analysis_val.md`.

| Model | answer_score Spearman | CCC | overall_performance Spearman | CCC |
|---|---|---|---|---|
| question_mean | -0.16 [-0.28, -0.04] | -0.066 | -0.17 | -0.081 |
| length_only | 0.45 [0.32, 0.55] | 0.255 | 0.49 | 0.253 |
| duration_only (diagnostic) | 0.40 [0.27, 0.52] | 0.227 | 0.44 | 0.232 |
| linguistic | 0.44 [0.30, 0.55] | 0.252 | 0.48 | 0.253 |
| embedding | 0.28 [0.16, 0.39] | 0.188 | 0.27 | 0.192 |
| embedding_ling | 0.42 [0.28, 0.54] | 0.267 | 0.43 | 0.259 |
| qtype_coverage | **0.46** [0.33, 0.56] | 0.268 | **0.50** | 0.257 |
| ling_qtype | 0.45 [0.30, 0.56] | 0.266 | 0.48 | 0.254 |
| DeBERTa v1 | 0.35 [0.20, 0.47] | 0.258 | 0.38 | 0.259 |
| **DeBERTa v2 (final)** | 0.43 [0.29, 0.54] | **0.328** | 0.45 | **0.308** |
| linguistic + DeBERTa v2 average | 0.44 | 0.300 | 0.48 | 0.288 |

Paired participant bootstrap against `length_only`, `answer_score` (95% CI):

| Model | Δ Spearman | Δ CCC | Spearman beyond length (partial) |
|---|---|---|---|
| linguistic | -0.01 [-0.06, +0.03] | -0.00 [-0.03, +0.02] | 0.04 [-0.10, +0.19] |
| embedding_ling | -0.03 [-0.09, +0.04] | +0.01 [-0.03, +0.06] | 0.09 [-0.04, +0.23] |
| qtype_coverage | +0.01 [-0.02, +0.04] | +0.01 [-0.00, +0.03] | 0.11 [-0.02, +0.23] |
| DeBERTa v2 | -0.02 [-0.09, +0.04] | **+0.07 [+0.02, +0.13]** | 0.09 [-0.04, +0.23] |

### Findings

1. **Answer length dominates.** Within 96% of the 76 questions, longer answers get *lower* scores. Word count and
   clip seconds correlate 0.95; holding seconds fixed, more words is still worse, so part of it is speaking rate.
2. **No text model ranks responses better than word count.** Every paired Δ Spearman interval contains 0. DeBERTa v2
   is the only model with a reliably better CCC: it ranks like word count but its predictions are better calibrated.
3. **DeBERTa does not judge relevance or coherence** (`reports/deberta_probe.md`). Paired with the *wrong* question,
   its validation Spearman is unchanged (0.425 → 0.426; its ranking agrees 0.96 with the original). With sentences
   shuffled it barely moves (0.413). Only shuffling every word changes it much. It responds to wording and
   length, not to whether the answer fits the question.
4. **Part of the length effect is written, scripted-sounding style** (`reports/label_drivers.md`, train). Written or
   LLM-style vocabulary ("fostering", "pivotal", "endeavour") and longer words are rated lower at the same length
   (partial Spearman -0.14 [-0.20, -0.07]). But it explains little of the length effect (-0.43 → -0.38), and adding
   it to the linguistic model does not improve validation (Δ -0.003), so it is used as feedback evidence only.
5. **Question identity does not help** (`question_mean` is negative on validation).
6. The labels are strongly inter-correlated, so text predicts a general impression more than separate skills.

### Test results (run once, 21 Oct 2026; n = 298 responses, 51 participants)

DeBERTa v2 was chosen on validation before the test split was opened. The linguistic row uses the earlier
13-feature set. Full tables: `reports/summary_test.md`, `reports/analysis_test.md`.

| Target | v2 Spearman [95% CI] | length_only | linguistic | v2 CCC | length_only CCC | v2 partial \| len |
|---|---|---|---|---|---|---|
| answer_score | 0.461 [0.33, 0.58] | 0.447 | 0.450 | 0.437 | 0.391 | 0.17 [0.05, 0.29] |
| overall_performance | 0.480 [0.34, 0.60] | 0.467 | 0.480 | 0.427 | 0.390 | 0.18 [0.05, 0.31] |

Ranking is indistinguishable from word count; v2 shows some signal beyond length on test.

## Question types and answer parts

[question_types.csv](question_types.csv) assigns each of the 76 questions to one of 6 types. Each type has a
checklist of what a good answer contains (`answer_parts.CHECKLIST`):

| Type | Questions | Answers | Checklist parts |
|---|---|---|---|
| `intro` | 2 | 385 | background, skills / experience, goals |
| `past_example` | 41 | 879 | a specific event, what they themselves did, the result, what they learned |
| `self_assess` | 10 | 224 | a clear claim, evidence for it; for weakness questions, how they are improving |
| `work_style` | 9 | 222 | concrete steps, a real example |
| `motivation` | 9 | 194 | the reason, a link to work |
| `personal` | 5 | 107 | the reason, reflection |

`answer_parts.py` scores every part with a local zero-shot NLI model
(`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`): once with the whole answer as premise, once per
sentence. The best-matching sentence is kept as evidence. Part score = max of the two.

- **Checked against hand labels** (`answer_parts_pilot.csv`: 60 train answers, 10 per type, labelled by Claude on
  1 Dec 2026; a human spot-check is still to do). The overall AUC is 0.85. Clear parts are reliable (background, claim, goals, specific event, result,
  evidence: AUC 0.9–1.0). Fuzzy parts are not (concrete steps, reflection, own action, link to work: about 0.5–0.6).
  Report: `reports/answer_parts_pilot.md`.
- **"Did they actually answer the question" was dropped.** The NLI model scored plainly valid answers near 0
  (e.g. "No, I will not." to the lottery question), so whether an answer is on topic is not checked.
- **Coverage does not predict the labels.** Within each type, coverage follows word count (+0.46 to +0.80), and raw
  coverage is *negative* against the labels because longer answers are rated lower. Holding length fixed it is
  about 0 (`reports/qtype_diagnostics.md`), even among the shortest third of answers. The question-type models tie
  with word count (table above).
- **Use:** feedback, not scoring. "You described the situation and what you did, but never said the result" is
  concrete and checkable. In this dataset, answers missing more parts were rated *higher* (because shorter), so
  this advice must be framed as interview good practice, not as a way to raise this dataset's score.

## Soft-skill evidence for feedback (`evidence.py`)

One record per answer in `outputs/text/evidence/evidence.jsonl`:

- **Delivery** (verbatim CrisperWhisper words, with timestamps): fillers, immediate repetitions, cut-off words,
  self-corrections ("I mean", "sorry"), and speech rate (slow / typical / fast against train 10th / 90th percentile).
- **Wording** (Whisper-large-v3 transcript): hedges, vague phrases ("and all", "stuff like that"), numbers, and "I" vs "we".
- **Content:** answer parts present and missing, with the matching sentence; word count percentile within the type.
- **Flags:** empty answer, very short (< 10 words), and ASR artefact (the whole transcript is a Whisper hallucination
  such as "Thanks for watching!").

**Do RecruitView's labels track them?** (`reports/evidence_label_check.md`, train). Holding length fixed, every
measure is within about ±0.10 of the labels: fillers +0.05, repetitions +0.08, hedges 0.00, part coverage -0.04.
The annotators did not rate these cues, so feedback must not present them as reasons for a score.

**Do human raters care about them elsewhere?** (`mit_check.py`, `reports/mit_check.md`). On the MIT Interview Dataset
(138 interviews, 69 participants, crowd ratings per whole interview), holding length fixed:

| Measure | NoFillers | Overall | RecommendHiring | StructuredAnswers | Focused |
|---|---|---|---|---|---|
| fillers per 100 words | **-0.64** | **-0.29** | **-0.27** | -0.13 | **-0.31** |
| self-corrections | -0.11 | **-0.23** | **-0.29** | **-0.23** | **-0.26** |
| casual words ("like", "so", "yeah") | **-0.24** | -0.17 | -0.18 | **-0.33** | **-0.25** |
| written-style vocabulary | -0.02 | +0.09 | +0.12 | +0.06 | +0.08 |

Bold: 95% CI from resampling participants excludes 0. Where raters are asked about them, fillers and
self-corrections clearly lower the ratings, overall and for hiring, so this evidence is backed by human judgement.
Answer length is slightly *positive* for MIT's Overall rating (+0.16), so "shorter is better" is specific to
RecruitView's annotations and should not become feedback. Caveats: MIT is small, rated per whole interview, and uses
human transcripts (the pipeline uses CrisperWhisper), so it validates what is measured, not the exact transcription.

### Delivery features (experiment, Oct 2026)

`delivery_features.py` and `transcribe_verbatim.py` build the verbatim and acoustic measures above (acoustic syllable
rate after de Jong & Wempe 2009, via Parselmouth; verbatim fillers via CrisperWhisper 2.0 turbo, non-commercial
research licence). CrisperWhisper finds 4790 um/uh across 2011 clips, against 14 in the Whisper-large-v3 transcripts.
As Ridge or SVR features they add nothing over the linguistic features (`train_feature_models.py`).

## Outputs (`outputs/text/`, not committed)

| Path | Contents |
|---|---|
| `features/responses.parquet` | ids, split, question, cleaned answer, all 4 labels, linguistic features |
| `features/emb_all-mpnet-base-v2_answer.npy` | answer embeddings, row-aligned with `responses.parquet` |
| `features/answer_parts.parquet` | per (response, part): whole-answer and best-sentence NLI scores, best sentence |
| `predictions/<model>.parquet` | `pred_<target>`; Ridge train rows are out-of-fold; `finetune_deberta-v3-base_v2` has out-of-fold train rows |
| `evidence/evidence.jsonl`, `evidence_measures.parquet` | per-answer feedback evidence and its numeric measures |
| `reports/` | all tables named above |
| `models/finetune_deberta-v3-base_v2/seed*/` | final model weights + label scaling |
| `wav/`, `verbatim/`, `delivery/` | 16 kHz audio, CrisperWhisper transcripts, delivery measures |

Join key for fusion: `id`. The audio branch names the participant column `user_id`; this branch keeps `user_no`.

## Limitations

- About 1.4k training responses from university students. Results may not generalise to other populations.
- Transcripts are ASR output. Real interviews need the same ASR to match training.
- The answer-part checker is unreliable on fuzzy parts, and its reference labels come from one labeller.
- Lexicon features count wording. They are evidence for feedback, not measures of confidence or ability.
