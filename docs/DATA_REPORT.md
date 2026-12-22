# Data report

**Source.** [MASSIVE 1.1](https://github.com/alexa/massive) by Amazon, downloaded from the bucket
linked in its README and checked against a pinned SHA-256. Licence: CC BY 4.0. Paper: FitzGerald et
al., [MASSIVE: A 1M-Example Multilingual Natural Language Understanding
Dataset](https://arxiv.org/abs/2204.08582). It localises the English SLURP collection of voice
assistant requests. Seven of its 52 locales are used: en-US, hi-IN, ta-IN, te-IN, bn-BD, kn-IN, ml-IN.

All numbers below come from `bhasha data-report` (`results/data_report.json`; per-language tables in
`results/data_report.md`).

## Size and balance

Every language has the same 16,521 sentences: 11,514 train, 2,033 dev, 2,974 test, with 60 intents.
The classes are very uneven. In train, `calendar_set` has 810 sentences and `cooking_query` has 4.
The largest class is 7.0% of test. That is why macro-F1 is the main metric: accuracy alone would hide
the small intents.

Dev and test each lack one intent (`audio_volume_other` in dev, `cooking_query` in test). Macro-F1 is
averaged over the 59 that occur. Several test intents have fewer than five sentences, so one sentence
can move macro-F1 noticeably. The bootstrap intervals include that.

## Noise

- **Tamil has the noisiest labels.** For 5.5% of its sentences most human judges said the intent is
  wrong, against 1.7% or less in the other languages. Tamil scores should be read with that in mind.
- **Hindi and Bengali mix in Latin letters most**, in 8.4% and 5.4% of sentences.
- **12.7% of Bengali text is not in Unicode NFC form.** The same letter is stored in two ways, so all
  text is normalised before use.
- **Localised, not only translated.** Workers replaced songs, places and food with local ones. Id 67
  asks for Queen in English, Arijit Singh in Hindi and an A. R. Rahman film song in Tamil.

## Leakage

**Across languages.** The corpus is parallel, so the Tamil test set is the English test set in Tamil.
If an English training sentence had its Tamil version in test, the test would be partly seen. The
official split goes by sentence id, and ids are shared by all languages. The code aligns the
languages by id and stops if any id, split or intent disagrees. No id is in two splits.

**Between source data and new target examples.** This one is easy to miss. Drawing "100 new Tamil
examples" from the full train split gives translations of English sentences the model already has.
A real team collecting Tamil data would get new meanings. So 2,000 train ids are set aside: their
English and Hindi versions are removed from training, and target examples come only from them. The
easier version is measured separately as the `overlap` setting.

**Repeated text.** Some short requests occur more than once in the original data, so a test sentence
can equal a train sentence in the same language even though the ids differ. This affects 22 English
and up to 158 Malayalam test sentences. The official test set is kept as it is for comparability, and
every macro-F1 is also computed without the 404 test ids whose text repeats a train text in *any* of
the seven languages (`macro_f1_clean` in `summary.json`).
