from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from bhasha.api import MAX_BATCH, MAX_CHARACTERS, create_app
from bhasha.artifacts import HeadCard, ServedHead
from bhasha.encode import FloatArray
from bhasha.models import LinearHead
from bhasha.service import Classifier

INTENTS = ("alarm_set", "play_music", "weather_query")


class KeywordEncoder:
    """One dimension per keyword, so each test sentence has a known answer."""

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> FloatArray:
        words = ("alarm", "இசை", "weather")
        return np.array([[float(w in text) for w in words] for text in texts], dtype=np.float32)


def served(scale: float, threshold: float) -> ServedHead:
    card = HeadCard(
        encoder="stub", trained_on="en+hi", n_target=0, temperature=1.0, threshold=threshold
    )
    head = LinearHead(np.eye(3, dtype=np.float32) * scale, np.zeros(3, dtype=np.float32))
    return ServedHead(card, head, INTENTS)


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    heads = {"zero_shot": served(1.0, 0.9), "all_targets": served(10.0, 0.9)}
    app = create_app(lambda: Classifier(KeywordEncoder(), heads), page=tmp_path / "absent")
    with TestClient(app) as test_client:
        yield test_client


def test_predict_ranks_intents_by_confidence(client: TestClient) -> None:
    body = client.post("/api/predict", json={"text": "இசை போடு"}).json()
    assert body["abstained"] is False
    assert body["intents"][0]["intent"] == "play_music"
    confidences = [item["confidence"] for item in body["intents"]]
    assert confidences == sorted(confidences, reverse=True)
    assert sum(confidences) == pytest.approx(1)


def test_model_choice_changes_the_answer_to_abstain(client: TestClient) -> None:
    request = {"text": "set an alarm", "model": "zero_shot"}
    body = client.post("/api/predict", json=request).json()
    assert body["abstained"] is True
    assert body["intents"][0]["intent"] == "alarm_set"


def test_batch_keeps_order_and_matches_single_predictions(client: TestClient) -> None:
    texts = ["weather today", "set an alarm", "இசை"]
    batch = client.post("/api/predict/batch", json={"texts": texts, "top_k": 1}).json()
    singles = [client.post("/api/predict", json={"text": t, "top_k": 1}).json() for t in texts]
    assert batch["predictions"] == singles


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"text": ""},
        {"text": "   "},
        {"text": "123 !?"},
        {"text": "a" * (MAX_CHARACTERS + 1)},
        {"text": "hi", "top_k": 0},
        {"text": "hi", "model": "gpt"},
        {"text": "hi", "language": "ta"},
        {"text": 5},
    ],
)
def test_invalid_predict_requests_are_rejected(client: TestClient, body: dict[str, object]) -> None:
    assert client.post("/api/predict", json=body).status_code == 422


@pytest.mark.parametrize("texts", [[], ["ok", " "], ["ok"] * (MAX_BATCH + 1)])
def test_invalid_batches_are_rejected(client: TestClient, texts: list[str]) -> None:
    assert client.post("/api/predict/batch", json={"texts": texts}).status_code == 422


def test_limits_themselves_are_accepted(client: TestClient) -> None:
    assert client.post("/api/predict", json={"text": "a" * MAX_CHARACTERS}).status_code == 200
    batch = client.post("/api/predict/batch", json={"texts": ["ok"] * MAX_BATCH})
    assert len(batch.json()["predictions"]) == MAX_BATCH


def test_health_describes_both_models(client: TestClient) -> None:
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert set(body["models"]) == {"zero_shot", "all_targets"}


def test_served_head_survives_saving(tmp_path: Path) -> None:
    original = served(2.0, 0.4)
    original.save(tmp_path, "zero_shot")
    loaded = ServedHead.load(tmp_path, "zero_shot")
    assert (loaded.card, loaded.intents) == (original.card, original.intents)
    assert np.array_equal(loaded.head.coef, original.head.coef)


def test_missing_artifact_says_how_to_make_it(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="bhasha export"):
        ServedHead.load(tmp_path, "zero_shot")
