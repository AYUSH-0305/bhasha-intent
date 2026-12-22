"""Prediction logic behind the API: encode, classify, and abstain when unsure."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from bhasha.artifacts import ServedHead
from bhasha.encode import FloatArray, SentenceEncoder
from bhasha.metrics import probabilities

HEAD_NAMES = ("zero_shot", "all_targets")


class Encoder(Protocol):
    def encode(self, texts: Sequence[str]) -> FloatArray: ...


@dataclass(frozen=True)
class Answer:
    """Intents by falling confidence. `abstained` means the top one is below the threshold."""

    ranked: tuple[tuple[str, float], ...]
    threshold: float

    @property
    def abstained(self) -> bool:
        return self.ranked[0][1] < self.threshold


class Classifier:
    def __init__(self, encoder: Encoder, heads: Mapping[str, ServedHead]) -> None:
        self._encoder = encoder
        self.heads = dict(heads)

    @classmethod
    def load(cls, folder: Path, threads: int | None = None) -> "Classifier":
        heads = {name: ServedHead.load(folder, name) for name in HEAD_NAMES}
        encoders = {served.card.encoder for served in heads.values()}
        if len(encoders) != 1:
            raise ValueError(f"Heads need different encoders: {sorted(encoders)}")
        return cls(SentenceEncoder(encoders.pop(), threads), heads)

    def predict(self, texts: Sequence[str], head: str, top_k: int) -> list[Answer]:
        served = self.heads[head]
        logits = served.head(self._encoder.encode(texts))
        answers = []
        for row in probabilities(logits, served.card.temperature):
            best = np.argsort(-row, kind="stable")[:top_k]
            answers.append(
                Answer(
                    ranked=tuple((served.intents[i], float(row[i])) for i in best),
                    threshold=served.card.threshold,
                )
            )
        return answers
