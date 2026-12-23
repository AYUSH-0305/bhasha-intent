# bhasha-intent

A team has labelled voice-assistant requests in English and Hindi only. How well does an intent
classifier trained on them work in **Tamil, Telugu, Bengali, Kannada and Malayalam**, and how many
labelled examples in the new language close the gap?

This repository answers that with an experiment on 60 intents from Amazon's MASSIVE data, a model
served over an API, and a page to try it on.

![The demo page: a Tamil sentence and its intent, with the same sentence in seven languages](docs/screenshots/page-desktop.png)

## What came out

Test split, 2,974 sentences per language, macro-F1, frozen LaBSE sentence vectors with a logistic
regression head. Brackets are 95% bootstrap intervals.

| Language | English + Hindi labels only | Plus 1,000 examples | Gap closed | All 11,514 examples in that language |
|---|---|---|---|---|
| Tamil | 0.660 [0.637, 0.686] | 0.694 [0.669, 0.718] | 34% | 0.760 [0.735, 0.789] |
| Telugu | 0.660 [0.635, 0.687] | 0.712 [0.684, 0.731] | 45% | 0.775 [0.749, 0.800] |
| Bengali | 0.701 [0.676, 0.729] | 0.716 [0.692, 0.743] | 24% | 0.761 [0.739, 0.789] |
| Kannada | 0.667 [0.641, 0.696] | 0.697 [0.673, 0.724] | 32% | 0.758 [0.735, 0.786] |
| Malayalam | 0.642 [0.620, 0.668] | 0.675 [0.653, 0.703] | 27% | 0.760 [0.738, 0.790] |

For reference, the same head scores 0.797 on English and 0.767 on Hindi.

- **Most of the ability carries over with no target labels.** Predicting the largest class scores 0.002.
- **50 or 100 examples did not measurably help this model.** For every language the interval of the
  improvement includes zero.
- **1,000 examples close 24% to 45% of the gap, not most of it.** I expected most of it.
- **English and Hindi labels are worth a lot.** With 1,000 target examples, having them as well adds
  0.117 to 0.146 macro-F1 over the target examples alone.
- **The encoder matters more than the number of examples.** Zero-shot, a character n-gram model stays
  at 0.013 to 0.034, multilingual MiniLM at 0.224 to 0.263, and LaBSE reaches 0.642 to 0.701.

![Macro-F1 against the number of target examples, for five models and five languages](results/test/transfer_curves.png)

### Where I was wrong
Eight expectations were written in [PLAN.md](PLAN.md) before anything ran.

- *1,000 examples close most of the gap.* They do not (above).
- *Models are over-confident on unseen languages.* Calibration error stayed at 0.017 to 0.032 on the
  five targets, against 0.023 on English. The "not sure" threshold still falls short: tuned for 95% accuracy on
  English and Hindi, it gives 90.7% to 93.2% on the targets, answering 51% to 55% of sentences.
- *LaBSE is best everywhere.* On Malayalam E5-small is ahead zero-shot, 0.689 to 0.642. Encoders
  were chosen without target data, so the choice stays, and this is its cost.
- A plain n-gram model trained on all 11,514 examples of a language scores 0.776 to 0.788, level with
  or slightly above LaBSE's 0.758 to 0.775. With enough labels the large encoder earns nothing here.

All tables: [results/test/tables.md](results/test/tables.md). Mistakes, read one by one:
[docs/ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md).

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Node 24. The first start downloads a 471 MB model from
Hugging Face. If loading fails with "bad allocation", close other programs: the machine is out of memory.

```sh
uv sync
cd web
npm ci
npm run build
cd ..
uv run uvicorn --factory bhasha.api:create_app --port 8000
```

Open http://127.0.0.1:8000. Or with Docker:

```sh
docker build -t bhasha-intent .
docker run -p 8000:8000 bhasha-intent
```

### API

```sh
curl localhost:8000/api/predict -H "Content-Type: application/json" -d '{"text": "நாளை மழை பெய்யுமா"}'
```
```json
{"abstained": false, "threshold": 0.76, "intents": [{"intent": "weather_query", "confidence": 0.9999}, ...]}
```

`POST /api/predict/batch` takes `{"texts": [...]}`, up to 64. Both accept `model` (`zero_shot` or
`all_targets`) and `top_k`. Text must contain a letter and be at most 500 characters; anything else gets
a 422 that says why. Interactive docs are at `/docs`.

**Latency** over HTTP, LaBSE on 4 threads of a GitHub runner (Intel Xeon 6973P-C), from
`results/latency.json`:

| Request | p50 | p95 |
|---|---|---|
| One sentence (500 requests) | 29.7 ms | 46.1 ms |
| Batch of 32 (40 requests) | 196.5 ms | 234.8 ms |

Latency on a laptop: not measured.

## How it works

```mermaid
flowchart LR
  M[MASSIVE 1.1<br/>7 languages, aligned by id] --> S[Splits<br/>+ 2,000 reserved ids]
  S --> V[Frozen encoder<br/>cached vectors]
  S --> T[TF-IDF]
  V --> H[Logistic regression head]
  T --> P[Predictions file]
  H --> P
  N[Fine-tuning notebook<br/>not run yet] -.-> P
  P --> R[Metrics, tables, figures]
  H --> A[artifacts/*.npz]
  A --> API[FastAPI]
  API --> W[React page]
  R --> W
```

- **Leakage.** MASSIVE is parallel: the same sentence exists in every language. Splits go by sentence
  id, and 2,000 training ids are reserved so that a "new" Tamil example is never the translation of
  an English sentence already trained on. Details: [docs/DATA_REPORT.md](docs/DATA_REPORT.md).
- **Selection.** Settings are chosen on English and Hindi only, by rehearsing English-to-Hindi
  transfer. Target-language labels are never used to choose anything.
- **Test set.** Scored once per model; [results/test_ledger.jsonl](results/test_ledger.jsonl) logs it.

Choices and alternatives are in [DECISIONS.md](DECISIONS.md), the served model in
[MODEL_CARD.md](MODEL_CARD.md), and a from-zero explanation in [LEARN.md](LEARN.md).

## Reproduce

```sh
uv run bhasha reproduce                               # every table and figure
uv run bhasha --config configs/smoke.yaml reproduce   # the same path on a tiny sample, as in CI
```

The full command downloads three encoders and ran out of memory on a busy 16 GB laptop. The published
numbers were made with the same steps on GitHub's free CPU runners, one job per model
(`.github/workflows/experiment.yml`). Finished stages are skipped, so in this repository, which
includes the predictions, use `uv run bhasha report --split test` and `uv run bhasha figures` to
rebuild the tables from them.

Checks: `uv run pytest`, `uv run ruff check src tests`, `uv run mypy`, and in `web/`: `npm test`, `npm run lint`.

**Fine-tuned transformer: not measured.** `notebooks/finetune_transformer.ipynb` trains one on a free GPU
and writes the same predictions format. CI only checks that it runs.

## Limits

- One dataset of short assistant commands, translated from English. Real requests are messier and mix
  languages more. Romanised input ("naalai mazhai varuma") was not measured.
- The Bengali is from Bangladesh (`bn-BD`), not India.
- Labels are imperfect: of 125 mistakes read, 33 had a questionable label. Tamil has the most label
  complaints from MASSIVE's own judges.
- The error analysis was done by an AI assistant, not native speakers. 28 of the 125 readings are
  marked for a native speaker to check.
- Some intents have fewer than five test sentences, so macro-F1 moves with single sentences.
- There is no "none of these" intent. Off-topic input is caught only when confidence happens to be low.
- Only the first 64 tokens of a text are read. Longer text is cut without a warning.
- The encoders are 8-bit versions. Scores vary slightly between CPUs. Full-precision scores: not measured.
- TF-IDF uses 3 random draws of target examples and 20,000 n-grams; the other models use 5 draws.
- "All 11,514 examples" also includes the reserved ids, so it is a ceiling, not a matched comparison.
- The demo sentences are from the dev split, picked before any model was scored.

## Credits

Data: [MASSIVE](https://github.com/alexa/massive) by Amazon, CC BY 4.0 (FitzGerald et al., 2022), built
on SLURP. Encoders: LaBSE (Google), multilingual E5 (Microsoft), multilingual MiniLM
(sentence-transformers). Typeface: Anek by Ek Type, OFL. Code: MIT.
