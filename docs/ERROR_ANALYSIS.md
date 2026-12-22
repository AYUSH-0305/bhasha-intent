# Error analysis

All mistakes here are from **dev**, never test, and from the zero-shot model (LaBSE vectors, trained on
English and Hindi). `bhasha errors` draws them at random, 25 per target language, and writes
`results/dev/errors.json`. Each of the 125 was read next to its English source and put in one group
in `results/dev/error_notes.csv`.

**Who read them.** The reading was done by an AI assistant, not by native speakers. In 28 of the 125
cases the group depends on how the Indic sentence reads; those have `native_check = yes` and should be
confirmed by a speaker. Treat the group sizes as indicative.

## Nearly half of the mistakes are not about transfer

Counting every dev mistake, not only the sample: the model makes 2,810 mistakes over the five target
languages, and for 1,279 of them (46%) it is also wrong on the English version of the same sentence.
Those sentences are hard in any language.

| Language | Mistakes | English version also wrong |
|---|---|---|
| Tamil | 580 | 266 |
| Telugu | 552 | 246 |
| Bengali | 503 | 251 |
| Kannada | 576 | 265 |
| Malayalam | 599 | 251 |

## What the 125 look like

| Group | Count | Example (id, language) | Label | Predicted |
|---|---|---|---|---|
| Questionable label | 33 | "when is my meeting" (8089, Bengali) | `calendar_set` | `calendar_query` |
| Meaning changed in translation | 25 | "what apple trading at", where Apple became the fruit (15043, Kannada) | `qa_stock` | `general_quirky` |
| No clear cause | 20 | "get recipe for making a hotdog", localised to paneer manchurian (10152, Telugu) | `cooking_recipe` | `takeaway_order` |
| Close intents | 18 | "siri cancel yoga alarms" (5100, Tamil) | `alarm_remove` | `calendar_remove` |
| Too little context | 16 | "details" (8899, Tamil) | `calendar_query` | `general_quirky` |
| One word dominates | 13 | "follow news about hilary email issue in future" (682, Tamil) | `news_query` | `email_sendemail` |

**Questionable labels.** "Browsing centers" and "google" are both labelled `qa_maths`. "What is a
fjord" is `qa_factoid`, while similar "what is a ..." sentences are `qa_definition`. A perfect score on
this data is neither possible nor desirable.

**Meaning changed in translation.** *Needs native check.* The wake word "olly" became the Tamil word
for thin and "death metal" became the material (id 251). "Trivia" became the Kannada adjective for
trivial (6420). "What is twenty four times twenty four" uses the word for occasions (13510). A team
writing its own Tamil requests would not have these errors, so the scores may understate real use.

**No clear cause.** The sentence and label look fine and the prediction is unrelated. This is the group
that looks most like a real transfer failure. Ten of the twenty are Telugu, but 25 sentences per
language are too few to conclude anything from that.

## What would help
- Merge or redefine `qa_factoid` and `qa_definition`, and `calendar_set` against `calendar_query` for
  reminders. More labelled data will not fix a boundary that annotators disagree on.
- Have a native speaker review the target-language test sentences before trusting small differences
  between languages.
