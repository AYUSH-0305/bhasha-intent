# Progress

## Done
- Data report, leakage checks, all CPU models, tuning rehearsal, dev results.
- Error analysis of 125 dev mistakes.
- Test split scored once per model; tables, figures, expectations checked in PLAN.md.
- API, two served heads, Docker image, latency, demo page, screenshots of every state.
- Fine-tuning notebook written; CI runs it in smoke mode.
- README, LEARN, RESUME_FACTS, MODEL_CARD.

## Next
- Nothing is required. After the notebook has been run: add its rows to the README and RESUME_FACTS.

## Blocked
- Nothing.

## Needs Ayushman
1. **Run `notebooks/finetune_transformer.ipynb`** on a free Colab or Kaggle GPU and follow its first cell.
   Until then the fine-tuned model is "not measured".
2. **Ask native speakers to check** the 28 rows with `native_check = yes` in `results/dev/error_notes.csv`.
   Then run `uv run bhasha errors`.
3. Optional: host the Docker image somewhere free. It needs room for a 471 MB model.
4. Optional: run `uv run bhasha latency` on your laptop when little else is open, for a laptop figure.

## Resuming
- Results changed? `uv run bhasha report --split test`, `uv run bhasha figures`, rebuild the page, then run the
  Capture workflow for new screenshots.
- Do not run `bhasha run --split test` again for the existing models. It would break "scored once".
