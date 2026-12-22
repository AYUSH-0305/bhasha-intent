"""Latency of the running API over HTTP, on real dev sentences. Writes results/latency.json."""

import http.client
import json
import os
import platform
import socket
import threading
import time
from pathlib import Path

import numpy as np
import uvicorn

from bhasha.api import create_app
from bhasha.data import Corpus
from bhasha.service import Classifier

SINGLE_REQUESTS = 500
BATCH_REQUESTS = 40
BATCH_SIZE = 32
WARM_UP = 20


def _time_requests(
    connection: http.client.HTTPConnection, path: str, bodies: list[bytes]
) -> list[float]:
    """Milliseconds per request, sent one after another on one connection."""
    timings = []
    for body in bodies:
        started = time.perf_counter()
        connection.request("POST", path, body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        response.read()
        timings.append((time.perf_counter() - started) * 1000)
        if response.status != 200:
            raise RuntimeError(f"{path} answered {response.status}")
    return timings


def _percentiles(timings: list[float]) -> dict[str, float | int]:
    p50, p95 = np.percentile(timings, [50, 95])
    return {
        "requests": len(timings),
        "p50_ms": round(float(p50), 1),
        "p95_ms": round(float(p95), 1),
    }


def _cpu_name() -> str:
    """The model name. `platform.processor()` only gives the architecture on Linux."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor()


def measure(corpus: Corpus, artifacts: Path, results: Path, threads: int) -> None:
    classifier = Classifier.load(artifacts, threads)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = uvicorn.Config(create_app(lambda: classifier), port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            time.sleep(0.05)
        rng = np.random.default_rng(0)
        rows = rng.choice(corpus.rows("dev"), SINGLE_REQUESTS + WARM_UP)
        languages = rng.choice(list(corpus.texts), len(rows))
        texts = [corpus.texts[lang][row] for lang, row in zip(languages, rows, strict=True)]
        singles = [json.dumps({"text": text}).encode() for text in texts]
        batches = [
            json.dumps({"texts": texts[start : start + BATCH_SIZE]}).encode()
            for start in rng.integers(0, SINGLE_REQUESTS - BATCH_SIZE, BATCH_REQUESTS)
        ]
        connection = http.client.HTTPConnection("127.0.0.1", port)
        _time_requests(connection, "/api/predict", singles[:WARM_UP])
        report = {
            "cpu": _cpu_name(),
            "logical_cpus": os.cpu_count(),
            "system": platform.platform(),
            "inference_threads": threads,
            "encoder": classifier.heads["all_targets"].card.encoder,
            "single": _percentiles(_time_requests(connection, "/api/predict", singles[WARM_UP:])),
            f"batch_of_{BATCH_SIZE}": _percentiles(
                _time_requests(connection, "/api/predict/batch", batches)
            ),
        }
        connection.close()
    finally:
        server.should_exit = True
        thread.join()
    path = results / "latency.json"
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))
