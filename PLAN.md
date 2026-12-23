# Plan

## Question
A team has labelled intent data in English and Hindi only. How well does a classifier carry over to
Tamil, Telugu, Bengali, Kannada and Malayalam, and how many labelled target examples close the gap?

## Scope
- Data: Amazon MASSIVE 1.1, seven locales, 60 intents, official train/dev/test splits.
- Models: majority class; TF-IDF character n-grams + logistic regression (raw script, and a variant
  that maps every Indic script onto Devanagari); three frozen multilingual sentence encoders +
  logistic regression head; a GPU notebook that fine-tunes a small multilingual transformer.
- Evaluation: zero-shot transfer, learning curves at 50/100/500/1000 target examples over five seeds,
  calibration, abstention, error analysis.
- FastAPI service, Docker image, CI smoke training, one-page React demo.

## Out of scope
Slot filling, speech, code-mixed or romanised input as a target, training an encoder on CPU,
public hosting, collecting new data.

## Protocol (fixed before any model was scored)
1. **Split by meaning.** MASSIVE is parallel: id 42 is the same sentence in every language. Official
   splits are assigned by id, so no meaning crosses splits; this is asserted in code and tests.
2. **Target pool is disjoint from the source.** 2,000 train ids are reserved. Their English and
   Hindi versions are removed from source training, and target examples are drawn only from them.
   Otherwise "100 new Tamil examples" would be translations of sentences already seen in English,
   and that is not what a team collecting new data gets. The easier overlapping setup is measured
   as an ablation.
3. **No target labels are used for selection.** Choosing a hyperparameter with 2,033 labelled Tamil
   dev sentences would contradict the question. Regularisation is chosen on English+Hindi dev. The
   encoder and the target-example weight are chosen by a rehearsal: train on English, treat Hindi
   as the new language, score on Hindi dev. Target dev is used for reporting and error reading only.
4. **Test once.** Development uses dev. Each scoring of the test split appends to
   `results/test_ledger.jsonl` with commit and config hash, so any repeat is visible.
5. Few-shot samples are uniform random draws, not class-balanced, and nested (50 ⊂ 100 ⊂ 500 ⊂ 1000)
   within a seed.
6. Confidence intervals: bootstrap over utterances; for multi-seed points, over seeds as well.

## Expectations written before running anything
- E1. TF-IDF transfers to the other scripts at roughly majority level.
- E2. Mapping scripts to Devanagari helps TF-IDF, most for Bengali (closest to Hindi).
- E3. LaBSE (trained on translation pairs) beats E5-small and MiniLM zero-shot.
- E4. MiniLM does badly on the five targets, which are not among its listed training languages.
- E5. Bengali, being Indo-Aryan like Hindi, transfers better than the four Dravidian languages.
- E6. Adding Hindi to English improves transfer to every target language.
- E7. 1,000 target examples close most of the gap for the embedding models.
- E8. Models are over-confident on unseen languages when calibrated on English+Hindi.

## What happened to the expectations
Added after the single test run. Numbers are test macro-F1 from `results/test/tables.md`, LaBSE unless stated.

| | Outcome | Evidence |
|---|---|---|
| E1 | Held | TF-IDF zero-shot accuracy 0.061 to 0.077; the majority class gets 0.070 |
| E2 | Held | Bengali gains most, 0.034 to 0.231; Tamil least, 0.013 to 0.044 |
| E3 | Partly | LaBSE leads on four languages; E5-small leads on Malayalam, 0.689 to 0.642 |
| E4 | Held | MiniLM 0.224 to 0.263 |
| E5 | Unclear | Bengali has LaBSE's best score, 0.701, but its interval overlaps the others; with E5-small, Malayalam is best |
| E6 | Held | +0.027 to +0.045; no interval includes zero |
| E7 | Wrong | 1,000 examples close 24% to 45% of the gap |
| E8 | Mostly wrong | Calibration error 0.017 to 0.032 on targets, 0.023 on English; accuracy above the threshold still misses its 95% goal, at 90.7% to 93.2% |

## Architecture
```
download -> data.py -> encode.py (cached embeddings) -> experiment.py -> results/<split>/*.npz
                                                                |
                                   metrics.py + report.py  <----+--> tables, figures, web JSON
artifacts/*.npz (heads) + encoder -> service.py -> FastAPI -> React page
```
Every model, the notebook included, writes the same predictions file. Metrics are computed from
those files by one piece of code.

## Data model
- `Utterance`: id, locale, split, intent, text.
- `RunKey`: model, regime, source, language, n_target, seed.
- Predictions file (`.npz`): `ids[n]`, `runs` (JSON list of RunKey), `pred[r,n]`, `conf[r,n]`,
  `conf_raw[r,n]`.

## Milestones
1. Data, leakage checks, data report.
2. Thin slice: one model, dev, metrics file, API answering.
3. All CPU models, tuning rehearsal, dev results. 4. Error analysis on dev.
5. Freeze, single test run, tables and figures. 6. API, latency, Docker.
7. Demo. 8. Notebook. 9. Docs, review, CI.
