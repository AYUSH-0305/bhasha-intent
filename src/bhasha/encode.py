"""Frozen multilingual sentence encoders, run as int8 ONNX on the CPU."""

import json
import unicodedata
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from numpy.typing import NDArray
from safetensors.numpy import load_file
from tokenizers import Padding, Tokenizer, Truncation

from bhasha.data import Corpus
from bhasha.paths import CACHE, MODELS

FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class EncoderSpec:
    repo: str
    revision: str
    onnx_file: str
    pooling: str
    prefix: str = ""
    # (repo, revision, file) of a final dense layer that the ONNX export leaves out.
    dense: tuple[str, str, str] | None = None


ENCODERS: dict[str, EncoderSpec] = {
    "e5-small": EncoderSpec(
        repo="Xenova/multilingual-e5-small",
        revision="761b726dd34fb83930e26aab4e9ac3899aa1fa78",
        onnx_file="onnx/model_int8.onnx",
        pooling="mean",
        prefix="query: ",
    ),
    "minilm": EncoderSpec(
        repo="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        revision="e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
        onnx_file="onnx/model_quint8_avx2.onnx",
        pooling="mean",
    ),
    "labse": EncoderSpec(
        repo="Xenova/LaBSE",
        revision="147002d501fc76ecd313c631999ea796520fea74",
        onnx_file="onnx/model_int8.onnx",
        pooling="cls",
        dense=(
            "sentence-transformers/LaBSE",
            "836121a0533e5664b21c7aacc5d22951f2b8b25b",
            "2_Dense/model.safetensors",
        ),
    ),
}
MAX_TOKENS = 64


class SentenceEncoder:
    """Text in, unit-length vectors out."""

    def __init__(self, name: str, threads: int | None = None) -> None:
        self.name = name
        self.spec = ENCODERS[name]
        model, vocabulary = (
            hf_hub_download(
                self.spec.repo, file, revision=self.spec.revision, local_dir=MODELS / name
            )
            for file in (self.spec.onnx_file, "tokenizer.json")
        )
        options = ort.SessionOptions()
        if threads is not None:
            options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
        self._inputs = {node.name for node in self._session.get_inputs()}
        self._dense: dict[str, FloatArray] | None = None
        if self.spec.dense is not None:
            repo, revision, file = self.spec.dense
            self._dense = load_file(
                hf_hub_download(repo, file, revision=revision, local_dir=MODELS / name)
            )
        tokenizer = Tokenizer.from_file(vocabulary)
        tokenizer.truncation = Truncation(MAX_TOKENS)
        self._tokenizer = tokenizer.compile()
        pad = next(
            (t for t in ("[PAD]", "<pad>") if self._tokenizer.token_to_id(t) is not None), None
        )
        if pad is None:
            raise RuntimeError(f"{name} tokenizer has no padding token")
        self._padding = Padding(pad_id=self._tokenizer.token_to_id(pad) or 0, pad_token=pad)

    def encode(self, texts: Sequence[str], batch_size: int = 32, workers: int = 1) -> FloatArray:
        # Similar lengths share a batch, so short sentences are not padded to the longest one.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        chunks = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
        with ThreadPoolExecutor(workers) as pool:
            encoded = list(
                pool.map(lambda chunk: self._encode_batch([texts[i] for i in chunk]), chunks)
            )
        result = np.empty((len(texts), encoded[0].shape[1]), dtype=np.float32)
        for chunk, vectors in zip(chunks, encoded, strict=True):
            result[chunk] = vectors
        return result

    def _encode_batch(self, texts: list[str]) -> FloatArray:
        # NFC, because the same Indic letter can be stored as one code point or two, and MASSIVE
        # and keyboards do not agree on which.
        prepared = [self.spec.prefix + unicodedata.normalize("NFC", text) for text in texts]
        tokens = self._tokenizer.encode_batch(prepared, padding=self._padding)
        ids = np.array([t.ids for t in tokens], dtype=np.int64)
        mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = self._session.run(
            ["last_hidden_state"], {k: v for k, v in feeds.items() if k in self._inputs}
        )[0]
        if self.spec.pooling == "cls":
            pooled = hidden[:, 0]
        else:
            weights = mask[:, :, None].astype(np.float32)
            pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
        if self._dense is not None:
            pooled = np.tanh(pooled @ self._dense["linear.weight"].T + self._dense["linear.bias"])
        return np.asarray(pooled / np.linalg.norm(pooled, axis=1, keepdims=True), dtype=np.float32)


def embedding_path(encoder: str, language: str, cache: Path = CACHE) -> Path:
    return cache / "embeddings" / encoder / f"{language}.npy"


def cache_embeddings(corpus: Corpus, encoder: str, cache: Path = CACHE, workers: int = 1) -> None:
    """Embed every utterance once. Frozen vectors use no labels, so all splits can be embedded.

    Languages are saved one at a time, so an interrupted run resumes where it stopped.
    """
    fingerprint = json.dumps([encoder, repr(ENCODERS[encoder]), MAX_TOKENS, "NFC"])
    stamp = cache / "embeddings" / encoder / "spec.json"
    if not stamp.exists() or stamp.read_text(encoding="utf-8") != fingerprint:
        for language in corpus.texts:
            embedding_path(encoder, language, cache).unlink(missing_ok=True)
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(fingerprint, encoding="utf-8", newline="\n")
    missing = [
        language
        for language in corpus.texts
        if not embedding_path(encoder, language, cache).exists()
    ]
    if not missing:
        return
    # Many single-threaded batches side by side: about twice the throughput of one multi-threaded
    # batch on a CPU that mixes fast and slow cores.
    model = SentenceEncoder(encoder, threads=1)
    for language in missing:
        vectors = model.encode(corpus.texts[language], workers=workers).astype(np.float16)
        path = embedding_path(encoder, language, cache)
        partial = path.with_suffix(".part.npy")
        np.save(partial, vectors)
        partial.replace(path)
        print(f"embedded {encoder}/{language}: {vectors.shape}", flush=True)


def load_embeddings(encoder: str, language: str, cache: Path = CACHE) -> FloatArray:
    return np.asarray(np.load(embedding_path(encoder, language, cache)), dtype=np.float32)
