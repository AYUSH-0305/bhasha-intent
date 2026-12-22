"""Stages run on their own, the way the experiment workflow runs them: one model per machine."""

from pathlib import Path

import pytest

from bhasha.cli import Pipeline
from bhasha.config import load_config
from bhasha.paths import CONFIGS


@pytest.fixture
def pipeline(tmp_path: Path) -> Pipeline:
    config = load_config(CONFIGS / "full.yaml")
    small = {"data_dir": "tests/fixtures", "results_dir": str(tmp_path), "pool_size": 60}
    budgets = {"budgets": [20], "demo_ids": [], "jobs": 1}
    return Pipeline(config.model_copy(update=small | budgets))


def test_dev_scoring_needs_no_other_models_tuning(pipeline: Pipeline) -> None:
    pipeline.tune(["majority"])
    pipeline.run("dev", ["majority"])
    assert pipeline.predictions("dev", "majority").exists()
    assert not (pipeline.results / "test_ledger.jsonl").exists()


def test_every_scoring_of_the_test_split_is_logged_once(
    pipeline: Pipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Pipeline, "encoder", "labse")
    pipeline.tune(["majority"])
    pipeline.run("test", ["majority"])
    pipeline.run("test", ["majority"])  # Already scored, so nothing runs and nothing is logged.
    assert len((pipeline.results / "test_ledger.jsonl").read_text().splitlines()) == 1
