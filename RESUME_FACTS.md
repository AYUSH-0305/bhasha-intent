# Resume facts

Run the commands from the repository root after `uv sync`. `bhasha report` recomputes the scores from
saved predictions; `bhasha figures` then writes the tables.

| Claim | Exact number | Command that proves it | File |
|---|---|---|---|
| Built intent classification for 7 languages and 60 intents | 7 languages, 60 intents, 16,521 sentences each | `uv run bhasha data-report` | `results/data_report.json` |
| Transfer from English + Hindi labels to five unseen languages | macro-F1 0.642 (Malayalam) to 0.701 (Bengali), majority baseline 0.002 | `uv run bhasha report --split test` | `results/test/summary.json`, `results/test/tables.md` |
| Same setting, accuracy | 70.8% to 74.7% | same | same |
| Upper bound with full target data, same method | macro-F1 0.758 to 0.775 | same | same |
| 1,000 target examples close part of the gap | 24% to 45% | same | same |
| English + Hindi labels add to 1,000 target examples | +0.117 to +0.146 macro-F1, no interval includes zero | same | same |
| Compared six models | majority, TF-IDF, script-folded TF-IDF, MiniLM, E5-small, LaBSE | same | same |
| Confidence intervals | 95%, 1,000 paired bootstrap resamples | same | `configs/full.yaml`, `src/bhasha/metrics.py` |
| "Not sure" option raises accuracy | default model, five targets: 73.6–76.0% overall, 91.3–93.0% when answering 56.2–59.8% of sentences | same | `results/test/tables.md` |
| Calibration under transfer | ECE 0.017 to 0.032 on the five targets, zero-shot | same | `results/test/tables.md` |
| Test set scored once per model | 6 ledger lines, one per model | `cat results/test_ledger.jsonl` | `results/test_ledger.jsonl` |
| Grouped 125 mistakes | 6 groups, 28 marked for native check | `uv run bhasha errors` | `results/dev/errors.json`, `docs/ERROR_ANALYSIS.md` |
| API latency, one sentence | p50 29.7 ms, p95 46.1 ms, 4 threads on a GitHub runner | `uv run bhasha latency --threads 4` (varies by machine) | `results/latency.json` |
| Automated tests | 61 Python and 10 web tests | `uv run pytest`; `npm test` in `web/` | `tests/`, `web/tests/` |

## Do not claim
- **That you fine-tuned a transformer**, or any number for one, until you have run the notebook.
- That the transfer model matches a model trained on the target language. It does not.
- That a few examples are enough. 50 and 100 showed no measurable gain with LaBSE.
- That LaBSE is best for every language. E5-small beat it on Malayalam.
- That native speakers checked the errors. An AI assistant read them.
- That you made the dataset or the encoders.
- State-of-the-art, production use, or users. None of these was tested.
- Support for romanised or code-mixed text. Not measured.
- The latency as a laptop figure, or without naming the machine.
- That it was built without AI help, if asked. Commits carry a co-author line.
