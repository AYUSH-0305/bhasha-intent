"""Classifiers. Each one trains on weighted blocks of rows and returns logits over all intents."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from bhasha.data import Corpus, IntArray
from bhasha.encode import FloatArray, load_embeddings
from bhasha.text import normalise, to_devanagari

# Logit for an intent absent from the training data: never predicted, still finite.
UNSEEN_LOGIT = -1e3
# Keeps a TF-IDF fit to seconds on a laptop.
MAX_NGRAMS = 20_000


@dataclass(frozen=True)
class Block:
    """Training rows in one language, all with the same sample weight."""

    language: str
    rows: IntArray
    weight: float = 1.0


class FittedModel(Protocol):
    def logits(self, language: str, rows: IntArray) -> FloatArray: ...


class Model(Protocol):
    def fit(
        self, blocks: Sequence[Block], c: float, start: FittedModel | None = None
    ) -> FittedModel:
        """`start` only speeds up the solver: the loss is convex, so the optimum is the same."""
        ...


@dataclass(frozen=True)
class LinearHead:
    """Linear map from a sentence vector to intent logits."""

    coef: FloatArray
    intercept: FloatArray

    def __call__(self, vectors: FloatArray) -> FloatArray:
        return np.asarray(vectors @ self.coef.T + self.intercept, dtype=np.float32)


def _labels_and_weights(
    corpus: Corpus, blocks: Sequence[Block]
) -> tuple[IntArray, NDArray[np.float64]]:
    labels = np.concatenate([corpus.labels[b.rows] for b in blocks])
    weights = np.concatenate([np.full(len(b.rows), b.weight) for b in blocks])
    return labels, weights


def _fit_logistic(
    features: FloatArray | sparse.csr_matrix,
    labels: IntArray,
    weights: NDArray[np.float64],
    c: float,
    n_classes: int,
    start: LinearHead | None = None,
) -> LinearHead:
    """Multinomial logistic regression, expanded to a row per intent."""
    model = LogisticRegression(alpha=1 / c, max_iter=1000, tol=1e-3, warm_start=start is not None)
    seen = np.unique(labels)
    if start is not None and len(seen) > 2:
        model.classes_ = seen
        model.coef_ = start.coef[seen]
        model.intercept_ = start.intercept[seen]
    model.fit(features, labels, sample_weight=weights)
    coef = np.zeros((n_classes, features.shape[1]), dtype=np.float32)
    intercept = np.full(n_classes, UNSEEN_LOGIT, dtype=np.float32)
    if len(model.classes_) == 2:
        # scikit-learn stores one row for two classes; the other class is its negative.
        half_coef, half_intercept = model.coef_[0] / 2, model.intercept_[0] / 2
        coef[model.classes_] = np.stack([-half_coef, half_coef])
        intercept[model.classes_] = [-half_intercept, half_intercept]
    else:
        coef[model.classes_] = model.coef_
        intercept[model.classes_] = model.intercept_
    return LinearHead(coef, intercept)


class MajorityModel:
    def __init__(self, corpus: Corpus) -> None:
        self._corpus = corpus

    def fit(
        self, blocks: Sequence[Block], c: float, start: FittedModel | None = None
    ) -> "FittedMajority":
        labels, weights = _labels_and_weights(self._corpus, blocks)
        share = np.bincount(labels, weights=weights, minlength=len(self._corpus.intents))
        with np.errstate(divide="ignore"):
            log_prior = np.maximum(np.log(share / share.sum()), UNSEEN_LOGIT)
        return FittedMajority(log_prior.astype(np.float32))


@dataclass(frozen=True)
class FittedMajority:
    log_prior: FloatArray

    def logits(self, language: str, rows: IntArray) -> FloatArray:
        return np.tile(self.log_prior, (len(rows), 1))


class TfidfModel:
    """Character n-grams within word boundaries. `folded` maps Indic scripts to Devanagari."""

    def __init__(self, corpus: Corpus, folded: bool) -> None:
        self._corpus = corpus
        self._clean: Callable[[str], str] = (
            (lambda text: to_devanagari(normalise(text))) if folded else normalise
        )

    def _texts(self, language: str, rows: IntArray) -> list[str]:
        return [self._clean(text) for text in self._corpus.take(language, rows)]

    def fit(
        self, blocks: Sequence[Block], c: float, start: FittedModel | None = None
    ) -> "FittedTfidf":
        vectoriser = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(1, 4),
            min_df=2,
            max_features=MAX_NGRAMS,
            sublinear_tf=True,
            lowercase=False,
            dtype=np.float32,
        )
        texts = [text for b in blocks for text in self._texts(b.language, b.rows)]
        features = vectoriser.fit_transform(texts)
        labels, weights = _labels_and_weights(self._corpus, blocks)
        initial = _carry_over(start, vectoriser) if isinstance(start, FittedTfidf) else None
        head = _fit_logistic(features, labels, weights, c, len(self._corpus.intents), initial)
        return FittedTfidf(self, vectoriser, head)


@dataclass(frozen=True)
class FittedTfidf:
    model: TfidfModel
    vectoriser: TfidfVectorizer
    head: LinearHead

    def logits(self, language: str, rows: IntArray) -> FloatArray:
        features = self.vectoriser.transform(self.model._texts(language, rows))
        return np.asarray(features @ self.head.coef.T + self.head.intercept, dtype=np.float32)


def _carry_over(start: FittedTfidf, vectoriser: TfidfVectorizer) -> LinearHead:
    """Starting weights for a new vocabulary: known n-grams keep theirs, new ones begin at zero."""
    old, new = start.vectoriser.vocabulary_, vectoriser.vocabulary_
    pairs = np.array([(old[gram], column) for gram, column in new.items() if gram in old])
    coef = np.zeros((len(start.head.coef), len(new)), dtype=np.float32)
    coef[:, pairs[:, 1]] = start.head.coef[:, pairs[:, 0]]
    return LinearHead(coef, start.head.intercept)


class EmbeddingModel:
    """Logistic regression on frozen sentence vectors."""

    def __init__(self, corpus: Corpus, encoder: str, cache: Path) -> None:
        self._corpus = corpus
        self._encoder = encoder
        self._cache = cache
        self._vectors: dict[str, FloatArray] = {}

    def vectors(self, language: str) -> FloatArray:
        if language not in self._vectors:
            self._vectors[language] = load_embeddings(self._encoder, language, self._cache)
        return self._vectors[language]

    def fit(
        self, blocks: Sequence[Block], c: float, start: FittedModel | None = None
    ) -> "FittedEmbedding":
        features = np.concatenate([self.vectors(b.language)[b.rows] for b in blocks])
        # Encoder dimensions differ in scale; standardising makes one C fit them all. The scaling
        # is folded back into the weights so that serving needs only a matrix product.
        mean, std = features.mean(axis=0), features.std(axis=0) + 1e-6
        labels, weights = _labels_and_weights(self._corpus, blocks)
        initial = None
        if isinstance(start, FittedEmbedding):
            initial = LinearHead(
                (start.head.coef * std).astype(np.float32), start.head(mean[None])[0]
            )
        head = _fit_logistic(
            (features - mean) / std, labels, weights, c, len(self._corpus.intents), initial
        )
        coef = (head.coef / std).astype(np.float32)
        intercept = (head.intercept - coef @ mean).astype(np.float32)
        return FittedEmbedding(self, LinearHead(coef, intercept))


@dataclass(frozen=True)
class FittedEmbedding:
    model: EmbeddingModel
    head: LinearHead

    def logits(self, language: str, rows: IntArray) -> FloatArray:
        return self.head(self.model.vectors(language)[rows])


def build_model(name: str, corpus: Corpus, cache: Path) -> Model:
    if name == "majority":
        return MajorityModel(corpus)
    if name in ("tfidf", "tfidf-folded"):
        return TfidfModel(corpus, folded=name == "tfidf-folded")
    return EmbeddingModel(corpus, name, cache)
