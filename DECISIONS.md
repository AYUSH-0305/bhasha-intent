# Decisions

| # | Choice | Alternatives | Reason |
|---|---|---|---|
| 1 | MASSIVE 1.1 tarball from Amazon's S3 bucket, SHA-256 pinned | Hugging Face loader | First-party source; plain JSONL; no loader script to trust. The seven locales are unchanged from 1.0. |
| 2 | 2,000 train ids reserved as the target pool and removed from the source | Sample targets from all train ids | Parallel data would make the "new" examples translations of sentences already trained on. |
| 3 | Select on English+Hindi only, with Hindi as a rehearsal target | Tune on each target's dev set | Tuning on 2,033 labelled Tamil sentences contradicts a budget of 50. |
| 4 | Encoders run as int8 ONNX, no PyTorch in the main project | sentence-transformers + PyTorch | Fits a 16 GB laptop, small image, same weights for research and serving. |
| 5 | Predictions are stored, metrics derived | Store metrics only | New metrics never need a rerun; the notebook only has to write predictions. |
| 6 | Error reading on dev, not test | Read test errors | Keeps the test split out of every human decision. |
