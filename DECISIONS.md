# Decisions

| # | Choice | Alternatives | Reason |
|---|---|---|---|
| 1 | MASSIVE 1.1 tarball from Amazon's S3 bucket, SHA-256 pinned | Hugging Face loader | First-party source; plain JSONL; no loader script to trust. The seven locales are unchanged from 1.0. |
| 2 | 2,000 train ids reserved as the target pool and removed from the source | Sample targets from all train ids | Parallel data would make the "new" examples translations of sentences already trained on. |
| 3 | Select on English+Hindi only, with Hindi as a rehearsal target | Tune on each target's dev set | Tuning on 2,033 labelled Tamil sentences contradicts a budget of 50. |
| 4 | Encoders run as int8 ONNX, no PyTorch in the main project | sentence-transformers + PyTorch | Fits a 16 GB laptop, small image, same weights for research and serving. |
| 5 | Predictions are stored, metrics derived | Store metrics only | New metrics never need a rerun; the notebook only has to write predictions. |
| 6 | Error reading on dev, not test | Read test errors | Keeps the test split out of every human decision. |
| 7 | Learning curves are run on test only; dev is used for tuning, thresholds and error reading | Curves on both splits | Nothing is chosen from the curves, and it halves the training time. |
| 8 | TF-IDF: multinomial logistic regression on the 20,000 most frequent n-grams, three seeds | Full vocabulary, five seeds | A fit took over a minute on the laptop. liblinear is deprecated in scikit-learn 1.10. |
| 9 | Few-shot fits start from the source-only weights | Cold start | The loss is convex, so the optimum is the same; a test checks this. |
| 10 | Text is NFC-normalised before encoding | Raw text | 12.7% of Bengali utterances are not NFC (`results/data_report.json`), and typed input may differ. |
| 11 | LaBSE's final dense layer is applied from the original repository | Use the ONNX output as is | The export stops at the transformer, so its first token is not yet the LaBSE sentence vector. |
| 12 | Encoding runs many single-threaded batches side by side | One multi-threaded batch | About twice as fast on a CPU with performance and efficiency cores. |
| 13 | Demo sentences were picked before any model was scored on them | Pick after seeing predictions | Avoids showing only successes. |
| 14 | The full experiment runs on GitHub's free CPU runners, one job per model | Run everything on the laptop | The laptop had under 1 GB of free memory and fits failed to allocate. Same code and commands; latency is still measured on the laptop, and vectors from both machines are compared. |
| 15 | Widened the tuning grids once (C up to 1, target weight up to 100) before any test scoring | Keep the first grids | In the first dev run E5-small chose the largest C and TF-IDF the largest weight, so the best value could have been outside. |
| 16 | Keep LaBSE as the served encoder although E5-small is better on Malayalam | Switch, or choose per language | The switch would be chosen on test results. The rehearsal is what a team without target labels could do. |
| 17 | Latency and screenshots come from a GitHub runner (`capture.yml`) | Measure on the laptop | The laptop was at 100% CPU and out of memory from other programs, so its timings would mean nothing. |
| 18 | The page never shows 100% or 0% confidence | Plain rounding | 0.998 is not certainty. |
| 19 | The bootstrap uses dense matrix products and caches each setting's resamples | Sparse products | The report took minutes; it now takes about one. The dev summary was identical before and after. |
