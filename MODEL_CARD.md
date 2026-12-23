# Model card: bhasha-intent

## The model
Two logistic regression heads over frozen LaBSE sentence vectors (768 numbers, int8 ONNX). Each maps a
sentence to one of the 60 MASSIVE intents, with a calibrated confidence and a "not sure" option.

| Head | Trained on | Temperature | Threshold |
|---|---|---|---|
| `zero_shot` | English and Hindi | 0.939 | 0.78 |
| `all_targets` (default) | the same, plus 1,000 examples in each of the five other languages | 0.967 | 0.76 |

Files: `artifacts/*.npz`. Rebuild them with `uv run bhasha export`.

## Intended use
Learning, demonstration, and as a baseline for short assistant commands in the seven languages.
Not for decisions about people, and not for production without testing on your own requests.

## Data
MASSIVE 1.1 (CC BY 4.0), official splits. 2,000 training ids are held out of the English and Hindi data
as the source of target examples. See `docs/DATA_REPORT.md`.

## Results on test (2,974 sentences per language)

"Answered" is the share of sentences above the threshold.

| Language | `zero_shot` macro-F1 | `all_targets` macro-F1 | `all_targets` accuracy | Answered | Accuracy when answered |
|---|---|---|---|---|---|
| English | 0.797 | 0.802 | 0.824 | 70.9% | 94.8% |
| Hindi | 0.767 | 0.769 | 0.807 | 66.3% | 94.0% |
| Tamil | 0.660 | 0.699 | 0.744 | 58.0% | 91.3% |
| Telugu | 0.660 | 0.711 | 0.751 | 57.3% | 93.0% |
| Bengali | 0.701 | 0.708 | 0.760 | 59.8% | 92.9% |
| Kannada | 0.667 | 0.705 | 0.747 | 58.1% | 92.9% |
| Malayalam | 0.642 | 0.680 | 0.736 | 56.2% | 92.7% |

The scores average five heads trained with different draws of the target examples; the shipped
`all_targets` head is one of them. Intervals are in `results/test/summary.json`.

## Known problems
- The threshold was set for 95% accuracy on English and Hindi. In the other languages, answered
  sentences are right less often than that.
- It always picks one of 60 intents. A request outside them can still get a confident answer.
- It confuses close intents, such as `calendar_set` and `alarm_set`, and follows single strong words.
- Only the first 64 tokens are read; the rest is ignored.
- Romanised text, code-mixing, dialects and speech recognition errors: not measured.
- Bengali examples are from Bangladesh. Performance on Indian Bengali: not measured.
- Fairness across groups of speakers: not measured; the data has no such information.
