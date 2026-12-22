"""The served classifiers: linear heads plus what is needed to turn a sentence into an answer."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from bhasha.models import LinearHead


class HeadCard(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    encoder: str
    trained_on: str
    n_target: int
    temperature: float
    threshold: float


@dataclass(frozen=True)
class ServedHead:
    card: HeadCard
    head: LinearHead
    intents: tuple[str, ...]

    def save(self, folder: Path, name: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / f"{name}.npz",
            coef=self.head.coef,
            intercept=self.head.intercept,
            intents=np.array(self.intents),
            card=np.array(self.card.model_dump_json()),
        )

    @classmethod
    def load(cls, folder: Path, name: str) -> "ServedHead":
        path = folder / f"{name}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run `bhasha export`.")
        with np.load(path, allow_pickle=False) as stored:
            return cls(
                card=HeadCard.model_validate_json(str(stored["card"])),
                head=LinearHead(stored["coef"], stored["intercept"]),
                intents=tuple(str(intent) for intent in stored["intents"]),
            )
