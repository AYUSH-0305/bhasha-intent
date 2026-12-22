"""Experiment configuration and the choices made by tuning."""

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bhasha.encode import ENCODERS

ModelName = Literal["majority", "tfidf", "tfidf-folded", "minilm", "e5-small", "labse"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CGrid(Strict):
    tfidf: list[float] = Field(min_length=1)
    embedding: list[float] = Field(min_length=1)


class TuningConfig(Strict):
    c_grid: CGrid
    weight_grid: list[float] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)


class ExperimentConfig(Strict):
    name: str
    data_dir: str
    results_dir: str
    split_seed: int
    pool_size: int = Field(gt=0)
    budgets: list[int] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    # TF-IDF fits are the slow ones on a CPU, so they get fewer repeats.
    tfidf_seeds: list[int] = Field(min_length=1)
    models: list[ModelName] = Field(min_length=1)
    overlap_ablation: bool
    tuning: TuningConfig
    bootstrap_resamples: int = Field(gt=0)
    abstain_accuracy: float = Field(gt=0, lt=1)
    jobs: int = Field(gt=0)
    encoder_workers: int = Field(gt=0)
    demo_ids: list[int]

    @model_validator(mode="after")
    def budgets_fit_pool(self) -> "ExperimentConfig":
        if max(self.budgets) > self.pool_size:
            raise ValueError("The largest budget must not exceed pool_size")
        return self

    @property
    def encoders(self) -> list[str]:
        return [name for name in self.models if name in ENCODERS]

    def seeds_for(self, model: str) -> list[int]:
        return self.tfidf_seeds if model.startswith("tfidf") else self.seeds

    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:12]


def load_config(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


class Tuning(Strict):
    """Settings chosen for one model, with every trial behind the choice."""

    model: str
    c: float
    # Target budget -> sample weight of each target example.
    weight: dict[int, float]
    # Hindi dev macro-F1 after training on English alone. Used to pick the encoder.
    rehearsal_macro_f1: float
    trials: list[dict[str, float | str]]

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.model_dump(), indent=1)
        (folder / f"{self.model}.json").write_text(text + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, folder: Path, model: str) -> "Tuning":
        return cls.model_validate_json((folder / f"{model}.json").read_text(encoding="utf-8"))


def choose_encoder(folder: Path, config: ExperimentConfig) -> str:
    """Encoder with the best rehearsal score. The CI smoke run has none and uses its last model."""
    if not config.encoders:
        return config.models[-1]
    return max(config.encoders, key=lambda name: Tuning.load(folder, name).rehearsal_macro_f1)
