# Learn this project from zero

## The idea in plain words

When you tell a phone "wake me at six", software must decide what you want: set an alarm, play music,
check the weather. That decision is **intent classification**: sentence in, one label out of a fixed
list (60 here).

To train it you need labelled sentences, and people must write the labels. Suppose a team has them in
English and Hindi only. Must they pay again for Tamil, Telugu, Bengali, Kannada and Malayalam?

Maybe not. Some models turn a sentence into a list of numbers (a **vector** or **embedding**) such that
sentences with the same meaning get similar numbers, *whatever the language*. If "wake me at six" and
its Tamil version land in the same place, a classifier that learned the English spot also works in
Tamil. That is **cross-lingual transfer**. With no target examples at all it is called **zero-shot**.

The project measures how well that works, and how much Tamil (and so on) data improves it.

### Words you need
| Word | Meaning |
|---|---|
| Source / target language | Where the labels are (English, Hindi) / where you want the model to work |
| Encoder | The pretrained network that makes vectors. Frozen here: never changed |
| Head | The small trained layer from vector to 60 intent scores. Here, logistic regression |
| TF-IDF n-grams | Counting short character pieces, giving rare pieces more weight. No neural network |
| Accuracy | Share of sentences that are right |
| Macro-F1 | F1 for each intent, then a plain average, so rare intents count as much as common ones |
| Calibration | When the model says 80%, is it right 80% of the time? |
| Abstain | Say "not sure" when confidence is under a threshold |
| Bootstrap interval | Re-score on many random resamples of the test set; the spread shows the uncertainty |

## One request, step by step

You type `நாளை மழை பெய்யுமா` ("will it rain tomorrow") and press the button.

1. **Browser** (`web/src/Board.tsx`). `problemWith` checks that the text is not empty, has a letter and
   is under 500 characters. `usePredictions` sends `POST /api/predict/batch`.
2. **API** (`src/bhasha/api.py`). Pydantic checks the same rules again, because a browser check can be
   bypassed. Bad input gets status 422.
3. **Service** (`src/bhasha/service.py`). `Classifier.predict` asks the encoder for a vector.
4. **Encoder** (`src/bhasha/encode.py`). The text is put in standard Unicode form (NFC), cut into
   word pieces, and run through LaBSE. The first position's output goes through one more layer and is
   scaled to length 1. Result: 768 numbers.
5. **Head** (`LinearHead` in `src/bhasha/models.py`). One matrix product gives 60 scores.
6. **Confidence** (`probabilities` in `src/bhasha/metrics.py`). Scores are divided by the temperature
   and passed through softmax, so they sum to 1.
7. **Decision.** If the best value is under the threshold, the answer is marked `abstained`.
8. **Browser** again. It shows the intent, or "Not sure" with the guesses drawn as outlines.

## How the training side runs

`bhasha reproduce` in `src/bhasha/cli.py` calls these stages. Finished stages are skipped.

1. Download and check the data, write the data report.
2. Embed every sentence once and save the vectors. Slow, but needed only once because the encoder
   never changes.
3. **Tune** on English and Hindi only.
4. **Score on dev** the two settings that the demo serves.
5. **Score on test**, once, and add a line to the ledger.
6. Turn predictions into tables, figures and `summary.json`, and export the two heads.

## Every important file

| File | What it does |
|---|---|
| `configs/full.yaml` | Every setting of the experiment |
| `src/bhasha/data.py` | Download, language alignment, splits, the separate target pool |
| `src/bhasha/text.py` | Unicode clean-up; mapping five scripts onto Devanagari |
| `src/bhasha/encode.py` | The three encoders and the vector cache |
| `src/bhasha/models.py` | Majority, TF-IDF and embedding classifiers |
| `src/bhasha/experiment.py` | Tuning, the list of training jobs, the test ledger |
| `src/bhasha/predictions.py` | The one file format that all models write |
| `src/bhasha/metrics.py` | F1, bootstrap, calibration, abstention |
| `src/bhasha/report.py`, `figures.py` | Predictions to summary, tables and plots |
| `src/bhasha/errors.py` | Draws mistakes to read and counts the notes |
| `src/bhasha/artifacts.py`, `service.py`, `api.py` | Saved heads, prediction logic, web service |
| `src/bhasha/latency.py` | Times the running API |
| `web/src/Board.tsx` | The yellow board: input, answer, seven languages |
| `web/src/Results.tsx` and the three chart files | The interactive results |
| `.github/workflows/ci.yml` | Checks on every push, including a tiny training run |
| `.github/workflows/experiment.yml` | The real experiment on GitHub's free machines |

## The five hardest decisions

**1. Where may the "new" Tamil examples come from?** MASSIVE has the same sentences in every language.
Drawing 100 Tamil sentences from the training set gives translations of English sentences the model
has already seen, which a real team would not have. So 2,000 meanings are set aside, removed from the
English and Hindi training data, and used only as the pool for new examples. The easier setup is
measured too, to see how much it would have flattered the result.

**2. How do you tune for Tamil without Tamil labels?** The usual way is to tune on the Tamil dev set.
But a team with 2,033 labelled Tamil sentences does not have a "50 examples" problem. So the problem is
rehearsed with languages the team has: train on English, pretend Hindi is new, and choose what works.

**3. How do you keep the test set honest?** Every choice was made before test scoring, and each scoring
adds a line to `results/test_ledger.jsonl`. Mistakes were read on dev. The learning curves were never
drawn on dev either, since nothing depended on them.

**4. Store predictions, not scores.** Each model saves its predicted label and confidence for every
sentence. Any metric can be added later without training again, and all models, including the GPU
notebook, are guaranteed to be scored by the same code.

**5. Laptop or somewhere else?** The laptop had under 1 GB of free memory and training failed with
memory errors. Shrinking the experiment would have weakened it. The same commands now run on
GitHub's free CPU machines, one model per machine. Latency is still measured on the laptop, and
vectors from both were compared to check that they match.

## What the results say

- Zero-shot, LaBSE scores 0.64 to 0.70 macro-F1 on the five new languages. The same method with all the
  labels of that language gets 0.76 to 0.78.
- 50 to 100 examples changed nothing measurable. 1,000 closed 24% to 45% of the gap.
- Nearly half of the zero-shot mistakes on dev (46%) also happen on the English version. They are about
  the task and its labels, not about language.
- Character n-grams cannot transfer across scripts: Tamil letters never appeared in training.
  Mapping every script to Devanagari helps, most for Bengali (0.034 to 0.231), because related words
  start to look alike. It is still far behind the encoders.

## 20 interview questions

1. **What does the project do?** It measures how an intent classifier trained on English and Hindi works
   in five other Indian languages, how much target data helps, and serves the result as an API and page.
2. **Why macro-F1?** Intents are very uneven: in train, the largest has 810 sentences and the smallest 4.
   Accuracy can look good while small intents fail. Macro-F1 counts each intent equally.
3. **How can a model classify Tamil without Tamil labels?** LaBSE was pretrained so that translations
   get nearby vectors. The head learns regions of that space from English and Hindi, and Tamil sentences
   land in the same regions.
4. **So is it really zero-shot?** For intent labels, yes. LaBSE itself saw Tamil text in pretraining. I say
   "no labelled Tamil examples", not "no Tamil".
5. **What is the main leakage risk?** The data is parallel. If splits were random per language, a Tamil test
   sentence could have its English translation in training. Splitting by sentence id prevents that.
6. **And the less obvious one?** Drawing few-shot examples from ids already in the source data. I reserve
   2,000 ids. I also measured the easier setup: the advantage was small, at most 0.017 macro-F1.
7. **How did you choose settings without target labels?** By a rehearsal: train on English, treat Hindi as
   the new language, and use what worked best. It chose LaBSE (0.706, MiniLM 0.688, E5-small 0.618).
8. **Was the rehearsal right?** Mostly. LaBSE was best in four of five languages. On Malayalam E5-small
   was better (0.689 to 0.642). Changing the choice after seeing that would be selecting on test.
9. **It rated MiniLM second. Was that right?** No. MiniLM fell to 0.224 to 0.263. Hindi is among its
   training languages and the five targets are not, so Hindi was a poor stand-in for them.
10. **How are the intervals made?** Resample the test sentences with replacement 1,000 times, re-score, and
    take the middle 95%. Training draws are resampled too. Comparisons use the same resample for both
    models, which removes the noise they share.
11. **Why is a paired comparison better?** Both models face the same hard and easy sentences. The
    difference varies less than each score, so smaller real effects become visible.
12. **What is calibration, and how did you do it?** Matching confidence to actual accuracy. I divide the
    scores by one number, the temperature, fitted on English and Hindi dev. It never changes which
    intent wins.
13. **Did calibration survive transfer?** Expected calibration error was 0.017 to 0.032 on the new languages. I had
    expected worse. But the threshold for 95% accuracy gave only 90.7% to 93.2% there.
14. **How should a product use "not sure"?** Ask the user to choose between the top intents. The threshold
    trades how often it answers against how often it is right; the page has a slider for that.
15. **Why logistic regression on frozen vectors?** Vectors are computed once, training is fast on a CPU,
    the problem is convex so results are stable, and serving needs one matrix product. The cost is that
    the encoder cannot adapt. The notebook tests that; it has not been run.
16. **Why did 50 examples not help?** With 60 intents that is under one example each, against 19,028
    English and Hindi sentences that already place most of the boundaries well.
17. **What are the example weights?** Target examples can count more than source ones in the loss, so
    50 are not drowned out. The weight for each budget was chosen in the rehearsal.
18. **When would you not use LaBSE?** With many labels in one language. TF-IDF trained on all 11,514
    examples scored 0.776 to 0.788, against 0.758 to 0.775 for LaBSE, without a 471 MB model.
19. **How fast is it?** p50 29.7 ms and p95 46.1 ms for one sentence over HTTP on a 4-thread GitHub runner.
    Nearly all of it should be the encoder, though I did not profile the parts.
20. **What would you do next?** Run the fine-tuning notebook, have native speakers check the flagged
    readings, test romanised and mixed-language input, and add an "outside these intents" class.
