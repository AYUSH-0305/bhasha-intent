import copy

import numpy as np
import pytest

from bhasha.data import LOCALES, SOURCES, Corpus, build_corpus, read_records, split_train
from bhasha.datareport import clean_mask, repeated_text
from bhasha.experiment import Experiment
from bhasha.paths import CONFIGS
from tests.conftest import FIXTURES


def test_languages_are_aligned_and_splits_partition_the_ids(corpus: Corpus) -> None:
    rows = np.concatenate([corpus.rows(split) for split in ("train", "dev", "test")])
    assert sorted(rows) == list(range(len(corpus.ids)))
    assert len(set(corpus.ids.tolist())) == len(corpus.ids)
    assert set(corpus.texts) == set(LOCALES)
    assert all(len(texts) == len(corpus.ids) for texts in corpus.texts.values())


@pytest.mark.parametrize(
    ("field", "value"), [("partition", "dev"), ("intent", "other"), ("id", "999999")]
)
def test_misaligned_language_is_rejected(field: str, value: str) -> None:
    records = {language: read_records(language, FIXTURES) for language in ("en", "ta")}
    broken = copy.deepcopy(records)
    broken["ta"][0][field] = value
    with pytest.raises(ValueError, match="not aligned"):
        build_corpus(broken)


def test_duplicate_ids_are_rejected() -> None:
    records = read_records("en", FIXTURES)
    with pytest.raises(ValueError, match="Duplicate"):
        build_corpus({"en": [*records, records[0]]})


def test_target_pool_shares_no_meaning_with_the_source(corpus: Corpus) -> None:
    split = split_train(corpus, pool_size=60, seed=13)
    assert not set(split.source) & set(split.pool)
    assert set(split.source) | set(split.pool) == set(corpus.rows("train"))


def test_draws_are_nested_repeatable_and_differ_by_seed(corpus: Corpus) -> None:
    split = split_train(corpus, pool_size=60, seed=13)
    small, large = split.draw(20, seed=1), split.draw(40, seed=1)
    assert set(small) < set(large) < set(split.pool)
    assert np.array_equal(small, split.draw(20, seed=1))
    assert not np.array_equal(small, split.draw(20, seed=2))


@pytest.mark.parametrize("n", [0, -1, 61])
def test_draw_outside_the_pool_is_rejected(corpus: Corpus, n: int) -> None:
    with pytest.raises(ValueError, match="between 1 and 60"):
        split_train(corpus, pool_size=60, seed=13).draw(n, seed=0)


def test_no_training_job_contains_a_held_out_row(corpus: Corpus) -> None:
    """The guard that matters: check the jobs themselves, not only the helper that builds them."""
    from bhasha.config import Tuning, load_config

    config = load_config(CONFIGS / "smoke.yaml")
    experiment = Experiment(config, corpus)
    choice = Tuning(
        model="tfidf",
        c=1.0,
        weight=dict.fromkeys(config.budgets, 1.0),
        rehearsal_macro_f1=0.0,
        trials=[],
    )
    train = set(corpus.rows("train"))
    for job in [*experiment.served_jobs(choice), *experiment.research_jobs(choice, overlap=True)]:
        rows = {language: set[int]() for language in corpus.texts}
        for block in job.blocks:
            rows[block.language] |= set(block.rows)
        assert set().union(*rows.values()) <= train
        if job.regime in ("few_shot", "all_targets"):
            source = rows["en"] | rows["hi"]
            target = set().union(*(r for lang, r in rows.items() if lang not in SOURCES))
            assert not source & target


def test_clean_mask_drops_text_seen_in_train_in_any_language() -> None:
    def record(identifier: str, split: str, text: str) -> dict[str, str]:
        return {"id": identifier, "partition": split, "intent": "a", "utt": text}

    corpus = build_corpus(
        {
            "en": [
                record("0", "train", "Play jazz!"),
                record("1", "test", "play  jazz"),
                record("2", "test", "stop"),
                record("3", "test", "go"),
            ],
            "ta": [
                record("0", "train", "ஜாஸ் வாசி"),
                record("1", "test", "ஜாஸ் போடு"),
                record("2", "test", "ஜாஸ் வாசி"),
                record("3", "test", "போ"),
            ],
        }
    )
    assert clean_mask(corpus, "test").tolist() == [False, False, True]
    assert repeated_text(corpus, "en")["test"] == {"repeated": 1, "repeated_with_other_intent": 0}
