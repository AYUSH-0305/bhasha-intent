"""The results format. Every model, the GPU notebook included, saves one of these per split."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class RunKey:
    """What was trained, on what, and which language was scored.

    regime: zero_shot   source languages only
            few_shot    source plus `n_target` target examples with meanings unseen in the source
            overlap     as few_shot, but the source keeps the English/Hindi versions of them
            all_targets source plus `n_target` examples of every target language at once
            target_only `n_target` target examples alone
            in_language full train split of the scored language (the reference ceiling)
    """

    model: str
    regime: str
    source: str
    language: str
    n_target: int = 0
    seed: int = 0


@dataclass(frozen=True)
class Predictions:
    ids: NDArray[np.int64]
    runs: tuple[RunKey, ...]
    pred: NDArray[np.uint8]
    conf: NDArray[np.float32]
    conf_raw: NDArray[np.float32]

    def __post_init__(self) -> None:
        shape = (len(self.runs), len(self.ids))
        for name in ("pred", "conf", "conf_raw"):
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, expected {shape}")

    def select(self, **criteria: object) -> list[int]:
        """Indices of runs whose fields match."""
        return [
            i
            for i, run in enumerate(self.runs)
            if all(getattr(run, field) == value for field, value in criteria.items())
        ]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            ids=self.ids,
            runs=np.array(json.dumps([asdict(run) for run in self.runs])),
            pred=self.pred,
            conf=self.conf,
            conf_raw=self.conf_raw,
        )

    @classmethod
    def load(cls, path: Path) -> "Predictions":
        with np.load(path, allow_pickle=False) as stored:
            return cls(
                ids=stored["ids"],
                runs=tuple(RunKey(**run) for run in json.loads(str(stored["runs"]))),
                pred=stored["pred"],
                conf=stored["conf"],
                conf_raw=stored["conf_raw"],
            )

    @classmethod
    def join(cls, parts: Sequence["Predictions"]) -> "Predictions":
        if any(not np.array_equal(part.ids, parts[0].ids) for part in parts):
            raise ValueError("Cannot join predictions over different utterances")
        return cls(
            ids=parts[0].ids,
            runs=tuple(run for part in parts for run in part.runs),
            pred=np.concatenate([part.pred for part in parts]),
            conf=np.concatenate([part.conf for part in parts]),
            conf_raw=np.concatenate([part.conf_raw for part in parts]),
        )
