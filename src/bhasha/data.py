"""MASSIVE download, loading and splits.

The corpus is parallel: one id is the same sentence in every language, with one intent and one
official split. `Corpus` keeps all languages aligned by row, so a set of row indices selects the
same meanings everywhere and a leak across languages would show up as an index overlap.
"""

import hashlib
import json
import shutil
import tarfile
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bhasha.paths import RAW

URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
SHA256 = "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"

LOCALES: dict[str, str] = {
    "en": "en-US",
    "hi": "hi-IN",
    "ta": "ta-IN",
    "te": "te-IN",
    "bn": "bn-BD",
    "kn": "kn-IN",
    "ml": "ml-IN",
}
LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "bn": "Bengali",
    "kn": "Kannada",
    "ml": "Malayalam",
}
SOURCES = ("en", "hi")
TARGETS = ("ta", "te", "bn", "kn", "ml")
SPLITS = ("train", "dev", "test")

IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class Corpus:
    """Row-aligned parallel corpus."""

    ids: IntArray
    split: NDArray[np.str_]
    labels: IntArray
    intents: tuple[str, ...]
    texts: dict[str, tuple[str, ...]]

    def rows(self, split: str) -> IntArray:
        return np.flatnonzero(self.split == split)

    def take(self, language: str, rows: Sequence[int] | IntArray) -> list[str]:
        texts = self.texts[language]
        return [texts[i] for i in rows]


def download(raw: Path = RAW) -> None:
    """Fetch the official tarball, verify it, and extract the seven locales and the licence."""
    if all((raw / f"{locale}.jsonl").exists() for locale in LOCALES.values()):
        return
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "massive-1.1.tar.gz"
    if not archive.exists():
        partial = archive.with_suffix(".part")
        with urllib.request.urlopen(URL) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        partial.replace(archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"{archive} has SHA-256 {digest}, expected {SHA256}. Delete and retry.")
    wanted = {f"1.1/data/{locale}.jsonl": f"{locale}.jsonl" for locale in LOCALES.values()}
    wanted |= {"1.1/LICENSE": "LICENSE", "1.1/NOTICE.md": "NOTICE.md"}
    with tarfile.open(archive) as tar:
        for member, name in wanted.items():
            source = tar.extractfile(member)
            if source is None:
                raise RuntimeError(f"{member} is missing from {archive}")
            # The final name appears only once complete, so an interrupted run is retried.
            partial = raw / f"{name}.part"
            with source, partial.open("wb") as out:
                shutil.copyfileobj(source, out)
            partial.replace(raw / name)


def read_records(language: str, raw: Path = RAW) -> list[dict[str, Any]]:
    """Raw MASSIVE records for one language, ordered by id."""
    with (raw / f"{LOCALES[language]}.jsonl").open(encoding="utf-8") as lines:
        records = [json.loads(line) for line in lines]
    return sorted(records, key=lambda record: int(record["id"]))


def build_corpus(records: dict[str, list[dict[str, Any]]]) -> Corpus:
    """Align languages by id, failing loudly if any id, split or intent disagrees."""
    reference = next(iter(records.values()))
    key = [(r["id"], r["partition"], r["intent"]) for r in reference]
    if len({identifier for identifier, _, _ in key}) != len(key):
        raise ValueError("Duplicate ids in the corpus")
    for language, rows in records.items():
        if [(r["id"], r["partition"], r["intent"]) for r in rows] != key:
            raise ValueError(f"{language} is not aligned with the other languages")
    intents = tuple(sorted({intent for _, _, intent in key}))
    index = {intent: i for i, intent in enumerate(intents)}
    return Corpus(
        ids=np.array([int(identifier) for identifier, _, _ in key]),
        split=np.array([split for _, split, _ in key]),
        labels=np.array([index[intent] for _, _, intent in key]),
        intents=intents,
        texts={lang: tuple(r["utt"] for r in rows) for lang, rows in records.items()},
    )


@lru_cache(maxsize=1)
def load_corpus(raw: Path = RAW) -> Corpus:
    download(raw)
    return build_corpus({language: read_records(language, raw) for language in LOCALES})


@dataclass(frozen=True)
class TrainSplit:
    """Official train rows divided into disjoint meanings for source and target data."""

    source: IntArray
    pool: IntArray

    def draw(self, n: int, seed: int) -> IntArray:
        """Uniform random target sample. Draws are nested: a larger n extends a smaller one."""
        if not 0 < n <= len(self.pool):
            raise ValueError(f"n must be between 1 and {len(self.pool)}, got {n}")
        return np.random.default_rng(seed).permutation(self.pool)[:n]


def split_train(corpus: Corpus, pool_size: int, seed: int) -> TrainSplit:
    train = corpus.rows("train")
    if not 0 < pool_size < len(train):
        raise ValueError(f"pool_size must be between 1 and {len(train) - 1}, got {pool_size}")
    shuffled = np.random.default_rng(seed).permutation(train)
    return TrainSplit(source=np.sort(shuffled[pool_size:]), pool=np.sort(shuffled[:pool_size]))
