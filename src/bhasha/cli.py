"""Command line. `bhasha reproduce` runs every stage; finished stages are skipped."""

import argparse
import json
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

from bhasha.artifacts import HeadCard, ServedHead
from bhasha.config import ExperimentConfig, Tuning, choose_encoder, load_config
from bhasha.data import SOURCES, load_corpus
from bhasha.datareport import write_report
from bhasha.encode import ENCODERS, cache_embeddings
from bhasha.errors import write_errors
from bhasha.experiment import Experiment, record_test_use
from bhasha.latency import measure
from bhasha.models import FittedEmbedding
from bhasha.paths import ARTIFACTS, CONFIGS, ROOT
from bhasha.predictions import Predictions
from bhasha.report import Summary, choose_threshold, served_groups, summarise, write_summary


class Pipeline:
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.data = ROOT / config.data_dir
        self.results = ROOT / config.results_dir
        self.tuning = self.results / "tuning"

    @cached_property
    def experiment(self) -> Experiment:
        return Experiment(self.config, load_corpus(self.data))

    def predictions(self, split: str, model: str) -> Path:
        return self.results / split / "predictions" / f"{model}.npz"

    def data_report(self) -> None:
        write_report(self.experiment.corpus, self.data, self.results)

    def embed(self, models: Sequence[str]) -> None:
        for name in models:
            if name in ENCODERS:
                cache_embeddings(self.experiment.corpus, name, workers=self.config.encoder_workers)

    def tune(self, models: Sequence[str]) -> None:
        for name in models:
            if (self.tuning / f"{name}.json").exists():
                continue
            choice = self.experiment.tune(name)
            choice.save(self.tuning)
            print(f"tuned {name}: C={choice.c}, target weights={choice.weight}", flush=True)

    def run(self, split: str, models: Sequence[str]) -> None:
        pending = [name for name in models if not self.predictions(split, name).exists()]
        if split == "test" and pending:
            record_test_use(self.results / "test_ledger.jsonl", self.config, pending)
        for name in pending:
            # Only the test split has the ablation, and only then must every encoder be tuned.
            overlap = split == "test" and self.config.overlap_ablation and name == self.encoder
            choice = Tuning.load(self.tuning, name)
            self.experiment.run(choice, split, overlap).save(self.predictions(split, name))
            print(f"scored {name} on {split}", flush=True)

    @cached_property
    def encoder(self) -> str:
        return choose_encoder(self.tuning, self.config)

    def report(self, split: str) -> None:
        summary = summarise(self.experiment.corpus, self.config, self.encoder, split, self.results)
        print(f"wrote {write_summary(summary, self.results)}")

    def errors(self) -> None:
        predictions = Predictions.load(self.predictions("dev", self.encoder))
        write_errors(self.experiment.corpus, predictions, self.results / "dev")

    def export(self) -> None:
        """Train and save the two heads that the API serves."""
        budget = max(self.config.budgets)
        choice = Tuning.load(self.tuning, self.encoder)
        dev = Summary(
            self.experiment.corpus, self.config, "dev", [self.predictions("dev", self.encoder)]
        )
        blocks = {
            "zero_shot": self.experiment.source_blocks(SOURCES),
            "all_targets": self.experiment.all_targets_job(choice, self.config.seeds[0]).blocks,
        }
        for regime, group_of in served_groups(self.encoder, budget).items():
            fitted = self.experiment.model(self.encoder).fit(blocks[regime], choice.c)
            if not isinstance(fitted, FittedEmbedding):
                raise TypeError("Only encoder models can be served")
            card = HeadCard(
                encoder=self.encoder,
                trained_on="en+hi" if regime == "zero_shot" else "en+hi+targets",
                n_target=0 if regime == "zero_shot" else budget,
                temperature=self.experiment.temperature(fitted),
                threshold=choose_threshold(dev, group_of, self.config.abstain_accuracy),
            )
            ServedHead(card, fitted.head, self.experiment.corpus.intents).save(ARTIFACTS, regime)
            print(f"exported {regime}: {card}")

    def examples(self) -> None:
        """Write the demo's sentences, all from the dev split, with their MASSIVE labels."""
        corpus = self.experiment.corpus
        row_of = {int(corpus.ids[row]): row for row in corpus.rows("dev")}
        chosen = [
            {
                "id": identifier,
                "intent": corpus.intents[corpus.labels[row_of[identifier]]],
                "texts": {name: texts[row_of[identifier]] for name, texts in corpus.texts.items()},
            }
            for identifier in self.config.demo_ids
        ]
        path = ROOT / "web" / "src" / "examples.json"
        path.write_text(
            json.dumps(chosen, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
        )

    def reproduce(self) -> None:
        models = list(self.config.models)
        self.data_report()
        self.embed(models)
        self.tune(models)
        for split in ("dev", "test"):
            self.run(split, models)
            self.report(split)
        if self.config.encoders:
            self.errors()
            self.export()
            self.examples()
        self.figures()

    def figures(self) -> None:
        # Plotting is a development dependency; the API image does not carry it.
        from bhasha.figures import write_all

        write_all(self.results)


def main() -> None:
    parser = argparse.ArgumentParser(prog="bhasha", description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIGS / "full.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("data-report", "errors", "export", "examples", "figures", "reproduce"):
        commands.add_parser(name)
    latency = commands.add_parser("latency")
    latency.add_argument("--threads", type=int, default=4)
    for name in ("embed", "tune", "run", "report"):
        command = commands.add_parser(name)
        if name != "report":
            command.add_argument("--model", action="append", help="default: every model")
        if name in ("run", "report"):
            command.add_argument("--split", choices=("dev", "test"), default="dev")
    arguments = parser.parse_args()

    pipeline = Pipeline(load_config(arguments.config))
    models: Sequence[str] = getattr(arguments, "model", None) or pipeline.config.models
    match arguments.command:
        case "data-report":
            pipeline.data_report()
        case "embed":
            pipeline.embed(models)
        case "tune":
            pipeline.tune(models)
        case "run":
            pipeline.run(arguments.split, models)
        case "report":
            pipeline.report(arguments.split)
        case "errors":
            pipeline.errors()
        case "export":
            pipeline.export()
        case "examples":
            pipeline.examples()
        case "figures":
            pipeline.figures()
        case "latency":
            measure(pipeline.experiment.corpus, ARTIFACTS, pipeline.results, arguments.threads)
        case "reproduce":
            pipeline.reproduce()


if __name__ == "__main__":
    main()
