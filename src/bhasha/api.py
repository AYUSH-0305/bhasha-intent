"""FastAPI app. Serves predictions and, when it has been built, the demo page."""

import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from bhasha.artifacts import HeadCard
from bhasha.paths import ARTIFACTS, ROOT
from bhasha.service import Answer, Classifier

MAX_CHARACTERS = 500
MAX_BATCH = 64


def _has_letters(text: str) -> str:
    text = text.strip()
    if not any(character.isalpha() for character in text):
        raise ValueError("text must contain at least one letter")
    return text


Text = Annotated[str, Field(min_length=1, max_length=MAX_CHARACTERS), AfterValidator(_has_letters)]
HeadName = Literal["zero_shot", "all_targets"]


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: HeadName = "all_targets"
    top_k: int = Field(default=3, ge=1, le=10)


class PredictRequest(Options):
    text: Text


class BatchRequest(Options):
    texts: list[Text] = Field(min_length=1, max_length=MAX_BATCH)


class ScoredIntent(BaseModel):
    intent: str
    confidence: float


class Prediction(BaseModel):
    """`abstained` is true when the best intent is below the model's confidence threshold."""

    abstained: bool
    threshold: float
    intents: list[ScoredIntent]


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


class Health(BaseModel):
    status: Literal["ok"]
    models: dict[str, HeadCard]


def _to_prediction(answer: Answer) -> Prediction:
    return Prediction(
        abstained=answer.abstained,
        threshold=answer.threshold,
        intents=[ScoredIntent(intent=name, confidence=value) for name, value in answer.ranked],
    )


def _load_default() -> Classifier:
    threads = os.environ.get("BHASHA_THREADS")
    return Classifier.load(ARTIFACTS, int(threads) if threads else None)


def create_app(load: Callable[[], Classifier] = _load_default, page: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.classifier = load()
        yield

    app = FastAPI(title="bhasha-intent", version="0.1.0", lifespan=lifespan)

    # Plain `def` endpoints run in a worker thread, so inference does not block the event loop.
    @app.get("/api/health")
    def health(request: Request) -> Health:
        classifier: Classifier = request.app.state.classifier
        cards = {name: served.card for name, served in classifier.heads.items()}
        return Health(status="ok", models=cards)

    @app.post("/api/predict")
    def predict(body: PredictRequest, request: Request) -> Prediction:
        classifier: Classifier = request.app.state.classifier
        return _to_prediction(classifier.predict([body.text], body.model, body.top_k)[0])

    @app.post("/api/predict/batch")
    def predict_batch(body: BatchRequest, request: Request) -> BatchPrediction:
        classifier: Classifier = request.app.state.classifier
        answers = classifier.predict(body.texts, body.model, body.top_k)
        return BatchPrediction(predictions=[_to_prediction(answer) for answer in answers])

    page = page or ROOT / "web" / "dist"
    if page.is_dir():
        app.mount("/", StaticFiles(directory=page, html=True))
    return app
