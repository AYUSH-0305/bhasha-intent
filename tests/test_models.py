import dataclasses
from pathlib import Path

import numpy as np
import pytest

from bhasha.data import Corpus
from bhasha.models import (
    UNSEEN_LOGIT,
    Block,
    EmbeddingModel,
    FittedEmbedding,
    MajorityModel,
    TfidfModel,
)
from bhasha.predictions import Predictions, RunKey


@pytest.fixture
def embedding_model(corpus: Corpus, tmp_path: Path) -> EmbeddingModel:
    """Vectors that carry the label plus noise, in place of a downloaded encoder."""
    rng = np.random.default_rng(0)
    folder = tmp_path / "embeddings" / "stub"
    folder.mkdir(parents=True)
    signal = np.eye(len(corpus.intents), 8)[corpus.labels]
    for language in corpus.texts:
        np.save(folder / f"{language}.npy", signal + rng.normal(0, 0.3, signal.shape))
    return EmbeddingModel(corpus, "stub", tmp_path)


def test_majority_predicts_the_commonest_training_intent(corpus: Corpus) -> None:
    rows = np.concatenate(
        [np.flatnonzero(corpus.labels == 2), np.flatnonzero(corpus.labels == 0)[:3]]
    )
    logits = MajorityModel(corpus).fit([Block("en", rows)], 1.0).logits("ta", np.arange(5))
    assert (logits.argmax(axis=1) == 2).all()


@pytest.mark.parametrize("folded", [False, True])
def test_tfidf_learns_its_training_language(corpus: Corpus, folded: bool) -> None:
    fitted = TfidfModel(corpus, folded).fit([Block("hi", corpus.rows("train"))], 10.0)
    dev = corpus.rows("dev")
    accuracy = np.mean(fitted.logits("hi", dev).argmax(axis=1) == corpus.labels[dev])
    assert accuracy > 2 / len(corpus.intents)


def test_warm_start_reaches_the_same_optimum(
    embedding_model: EmbeddingModel, corpus: Corpus
) -> None:
    train, dev = corpus.rows("train"), corpus.rows("dev")
    start = embedding_model.fit([Block("en", train)], 0.1)
    blocks = [Block("en", train), Block("ta", train[:40], 5.0)]
    cold = embedding_model.fit(blocks, 0.1).logits("ta", dev)
    warm = embedding_model.fit(blocks, 0.1, start).logits("ta", dev)
    np.testing.assert_allclose(cold, warm, atol=0.05)


def test_weights_act_like_repeated_rows(embedding_model: EmbeddingModel, corpus: Corpus) -> None:
    train, dev = corpus.rows("train"), corpus.rows("dev")
    # Equal weights everywhere keep the standardisation the same in both fits.
    weighted = embedding_model.fit([Block("en", train, 3.0)], 0.1).logits("en", dev)
    repeated = embedding_model.fit([Block("en", np.tile(train, 3))], 0.1).logits("en", dev)
    np.testing.assert_allclose(weighted, repeated, atol=0.05)


@pytest.mark.parametrize("n_intents", [2, 3])
def test_intents_missing_from_training_are_never_predicted(
    embedding_model: EmbeddingModel, corpus: Corpus, n_intents: int
) -> None:
    train = corpus.rows("train")
    rows = train[corpus.labels[train] < n_intents]
    fitted = embedding_model.fit([Block("en", rows)], 0.1)
    assert isinstance(fitted, FittedEmbedding)
    logits = fitted.logits("en", rows)
    assert (logits[:, n_intents:] <= UNSEEN_LOGIT / 2).all()
    assert np.mean(logits.argmax(axis=1) == corpus.labels[rows]) > 0.9


def test_predictions_survive_saving_and_joining(tmp_path: Path) -> None:
    key = RunKey("m", "few_shot", "en+hi", "ta", 50, 1)
    part = Predictions(
        ids=np.array([3, 7]),
        runs=(key,),
        pred=np.array([[1, 2]], dtype=np.uint8),
        conf=np.array([[0.5, 0.6]], dtype=np.float32),
        conf_raw=np.array([[0.7, 0.8]], dtype=np.float32),
    )
    joined = Predictions.join(
        [part, dataclasses.replace(part, runs=(dataclasses.replace(key, seed=2),))]
    )
    joined.save(tmp_path / "p.npz")
    loaded = Predictions.load(tmp_path / "p.npz")
    assert loaded.runs == joined.runs
    assert np.array_equal(loaded.pred, joined.pred)
    with pytest.raises(ValueError, match="different utterances"):
        Predictions.join([part, dataclasses.replace(part, ids=np.array([3, 8]))])
    with pytest.raises(ValueError, match="expected"):
        dataclasses.replace(part, conf=np.zeros((2, 2), dtype=np.float32))
