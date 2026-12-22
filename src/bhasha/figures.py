"""Every table and figure in the docs, drawn from results/<split>/summary.json."""

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

from bhasha.data import LANGUAGE_NAMES, TARGETS

INK, MUTED, RULE, SIGNAL = "#1A1A17", "#55554E", "#D9D9D2", "#0B4F9E"
MODEL_NAMES = {
    "majority": "Majority class",
    "tfidf": "TF-IDF",
    "tfidf-folded": "TF-IDF, scripts folded",
    "minilm": "MiniLM",
    "e5-small": "E5-small",
    "labse": "LaBSE",
    "finetuned": "Fine-tuned transformer",
}
REGIME_NAMES = {"zero_shot": "English + Hindi only", "all_targets": "With target examples"}
Row = dict[str, Any]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": RULE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": RULE,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def pick(summary: Row, **criteria: object) -> Row | None:
    """The one score row matching the criteria, or None if that setting was not run."""
    found = [r for r in summary["scores"] if all(r[k] == v for k, v in criteria.items())]
    if len(found) > 1:
        raise ValueError(f"{criteria} matches {len(found)} rows")
    return found[0] if found else None


def models_in(summary: Row) -> list[str]:
    present = {row["model"] for row in summary["scores"]}
    return [name for name in MODEL_NAMES if name in present]


def transfer_curves(summary: Row, path: Path) -> None:
    budgets = [0, *summary["budgets"]]
    chosen = summary["selected_encoder"]
    figure, axes = plt.subplots(1, 5, figsize=(12, 3.4), sharey=True, layout="constrained")
    for axis, language in zip(axes, TARGETS, strict=True):
        for model in models_in(summary):
            rows = [
                pick(
                    summary,
                    model=model,
                    source="en+hi",
                    language=language,
                    n_target=n,
                    regime="few_shot" if n else "zero_shot",
                )
                for n in budgets
            ]
            points = [(n, r["macro_f1"]) for n, r in zip(budgets, rows, strict=True) if r]
            x = [n**0.5 for n, _ in points]
            y = [f1["value"] for _, f1 in points]
            main = model == chosen
            axis.plot(
                x,
                y,
                color=SIGNAL if main else MUTED,
                linewidth=2 if main else 1,
                marker="o",
                markersize=4 if main else 2.5,
                alpha=1 if main else 0.7,
            )
            if main:
                axis.fill_between(
                    x,
                    [f1["low"] for _, f1 in points],
                    [f1["high"] for _, f1 in points],
                    color=SIGNAL,
                    alpha=0.15,
                    linewidth=0,
                )
            if language == TARGETS[-1]:
                axis.annotate(
                    MODEL_NAMES[model],
                    (x[-1], y[-1]),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    color=INK,
                    fontweight="bold" if main else "normal",
                )
        ceiling = pick(summary, model=chosen, regime="in_language", language=language)
        if ceiling:
            axis.axhline(
                ceiling["macro_f1"]["value"], color=INK, linewidth=1, linestyle=(0, (4, 3))
            )
        axis.set_title(LANGUAGE_NAMES[language])
        axis.set_xticks([n**0.5 for n in budgets], [str(n) for n in budgets], rotation=45)
        axis.set_ylim(0, 1)
    axes[0].set_ylabel("Macro-F1")
    figure.supxlabel(
        "Labelled target-language examples added to English + Hindi (square-root scale). "
        f"Dashed: {MODEL_NAMES[chosen]} trained on the full train split of that language.",
        fontsize=9,
        color=MUTED,
    )
    figure.savefig(path)
    plt.close(figure)


def calibration(summary: Row, path: Path) -> None:
    figure, axes = plt.subplots(
        2, 7, figsize=(12, 4.2), sharex=True, sharey=True, layout="constrained"
    )
    for line, (regime, block) in zip(axes, summary["abstention"].items(), strict=True):
        for axis, language in zip(line, block["languages"], strict=True):
            bins = language["reliability"]
            axis.plot([0, 1], [0, 1], color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
            axis.plot(
                [b["confidence"] for b in bins],
                [b["accuracy"] for b in bins],
                color=SIGNAL,
                marker="o",
                markersize=3,
                linewidth=1.5,
            )
            axis.set_title(LANGUAGE_NAMES[language["language"]])
        line[0].set_ylabel(f"{REGIME_NAMES[regime]}\n\nAccuracy")
    figure.supxlabel(
        "Confidence. Points below the diagonal are over-confident.", fontsize=9, color=MUTED
    )
    figure.savefig(path)
    plt.close(figure)


def coverage(summary: Row, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
    for axis, (regime, block) in zip(axes, summary["abstention"].items(), strict=True):
        ends = []
        for language in block["languages"]:
            # Below 20% coverage accuracy rests on few sentences and the lines only cross.
            points = [
                p for p in language["curve"] if p["accuracy"] is not None and p["coverage"] >= 0.2
            ]
            seen = language["language"] not in TARGETS
            axis.plot(
                [p["coverage"] for p in points],
                [p["accuracy"] for p in points],
                color=MUTED if seen else SIGNAL,
                linewidth=1.5,
            )
            ends.append((points[0]["accuracy"], LANGUAGE_NAMES[language["language"]]))
        for (accuracy, name), y in zip(
            sorted(ends), spread([a for a, _ in sorted(ends)]), strict=True
        ):
            axis.annotate(name, (1, accuracy), xytext=(1.03, y), va="center", fontsize=8)
        axis.set_title(REGIME_NAMES[regime])
        axis.set_xlabel("Share of sentences answered")
        axis.set_xlim(0.2, 1.2)
        axis.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_ylabel("Accuracy on answered sentences")
    figure.savefig(path)
    plt.close(figure)


def spread(values: list[float], gap: float = 0.022) -> list[float]:
    """Push sorted label positions apart so that they do not overlap."""
    placed: list[float] = []
    for value in values:
        placed.append(max(value, placed[-1] + gap) if placed else value)
    return placed


def _cell(row: Row | None, metric: str = "macro_f1") -> str:
    if row is None:
        return "not measured"
    score = row[metric]
    return f"{score['value']:.3f} [{score['low']:.3f}, {score['high']:.3f}]"


def _table(header: list[str], body: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *body]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def tables(summary: Row) -> str:
    chosen, budgets = summary["selected_encoder"], summary["budgets"]
    models = models_in(summary)
    parts = [
        f"# Results on the {summary['split']} split",
        f"Generated by `bhasha figures` from `summary.json`. {summary['utterances']} sentences per "
        "language. Brackets are 95% bootstrap intervals.",
    ]
    for metric, name in (("macro_f1", "Macro-F1"), ("accuracy", "Accuracy")):
        parts += [
            f"## Zero-shot: trained on English + Hindi ({name})",
            _table(
                ["Language", *(MODEL_NAMES[m] for m in models)],
                [
                    [
                        label,
                        *(
                            _cell(
                                pick(
                                    summary,
                                    model=m,
                                    regime="zero_shot",
                                    source="en+hi",
                                    language=lang,
                                ),
                                metric,
                            )
                            for m in models
                        ),
                    ]
                    for lang, label in LANGUAGE_NAMES.items()
                ],
            ),
        ]
    for model in models:
        if model == "majority":
            continue
        body = []
        for lang in TARGETS:
            settings: list[Row] = [
                {"regime": "zero_shot", "source": "en+hi", "n_target": 0},
                *({"regime": "few_shot", "source": "en+hi", "n_target": n} for n in budgets),
                {"regime": "in_language", "source": lang},
            ]
            cells = [_cell(pick(summary, model=model, language=lang, **s)) for s in settings]
            body.append([LANGUAGE_NAMES[lang], *cells])
        parts += [
            f"## Learning curve: {MODEL_NAMES[model]} (macro-F1)",
            _table(
                ["Language", "0", *map(str, budgets), "Full train split, that language only"], body
            ),
        ]
    parts += [
        f"## Share of the gap closed: {MODEL_NAMES[chosen]}",
        _table(
            ["Language", "Zero-shot", "In-language", *(f"{n} examples" for n in budgets)],
            [
                [
                    LANGUAGE_NAMES[gap["language"]],
                    f"{gap['zero_shot']:.3f}",
                    f"{gap['in_language']:.3f}",
                    *("n/a" if v is None else f"{v:.0%}" for v in gap["closed"].values()),
                ]
                for gap in summary["gaps"]
                if gap["model"] == chosen
            ],
        ),
        f"## Paired differences in macro-F1: {MODEL_NAMES[chosen]}",
        _table(
            ["Comparison", "Language", "Examples", "Difference"],
            [
                [
                    c["contrast"],
                    LANGUAGE_NAMES[c["language"]],
                    str(c["n_target"]),
                    f"{c['macro_f1']['value']:+.3f} "
                    f"[{c['macro_f1']['low']:+.3f}, {c['macro_f1']['high']:+.3f}]",
                ]
                for c in sorted(summary["contrasts"], key=lambda c: (c["contrast"], c["n_target"]))
                if c["model"] == chosen
            ],
        ),
    ]
    for regime, block in summary["abstention"].items():
        body = []
        for entry in block["languages"]:
            row = pick(
                summary,
                model=chosen,
                regime=regime,
                source="en+hi",
                language=entry["language"],
            )
            at = entry["at_threshold"]
            if row is None:
                continue
            answered = "n/a" if at["accuracy"] is None else f"{at['accuracy']:.3f}"
            body.append(
                [
                    LANGUAGE_NAMES[entry["language"]],
                    f"{row['accuracy']['value']:.3f}",
                    f"{row['ece_uncalibrated']:.3f}",
                    f"{row['ece']:.3f}",
                    f"{at['coverage']:.3f}",
                    answered,
                ]
            )
        parts += [
            f"## Calibration and abstention: {MODEL_NAMES[chosen]}, {REGIME_NAMES[regime].lower()}",
            f"Threshold {block['threshold']:.2f}, chosen on English and Hindi dev for "
            f"{summary['abstain_accuracy']:.0%} accuracy.",
            _table(
                [
                    "Language",
                    "Accuracy",
                    "ECE before",
                    "ECE after",
                    "Answered",
                    "Accuracy when answered",
                ],
                body,
            ),
        ]
    parts += [
        "## Check: held-out sentences that repeat a training text removed",
        f"{summary['utterances_clean']} of {summary['utterances']} sentences remain. "
        f"{MODEL_NAMES[chosen]}, macro-F1.",
        _table(
            [
                "Language",
                "Zero-shot, all",
                "Zero-shot, clean",
                "In-language, all",
                "In-language, clean",
            ],
            [
                [
                    label,
                    *(
                        f"{value:.3f}"
                        for regime, source in (("zero_shot", "en+hi"), ("in_language", lang))
                        if (
                            row := pick(
                                summary, model=chosen, regime=regime, source=source, language=lang
                            )
                        )
                        for value in (row["macro_f1"]["value"], row["macro_f1_clean"])
                    ),
                ]
                for lang, label in LANGUAGE_NAMES.items()
            ],
        ),
    ]
    return "\n\n".join(parts) + "\n"


def write_all(results: Path) -> None:
    for split in ("dev", "test"):
        source = results / split / "summary.json"
        if not source.exists():
            continue
        summary = json.loads(source.read_text(encoding="utf-8"))
        folder = source.parent
        transfer_curves(summary, folder / "transfer_curves.png")
        calibration(summary, folder / "calibration.png")
        coverage(summary, folder / "coverage.png")
        (folder / "tables.md").write_text(tables(summary), encoding="utf-8", newline="\n")
        print(f"wrote tables and figures to {folder}")
