"""Charts for the README, made only from the saved results.

    python -m src.charts
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.data import RESULTS, ROOT, read_json  # noqa: E402

FIGURES = ROOT / "reports" / "figures"
BLUE, ORANGE, GRAY, INK, SOFT, GRID = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666", "#e6e6e6"
COLOR = {"main": BLUE, "second": ORANGE, "fr": GRAY}
NAME = {"main": "opus-mt-en-fr (main)", "second": "opus-mt-tc-big-en-fr (second)", "fr": "Human reference"}
CHECKS = {"unusual_term": "Unusual term", "name_changed": "Name changed", "handle_or_link_changed": "@name, #tag or link changed",
          "characters_dropped": "@, # or a foreign letter dropped", "number_changed": "Number changed", "negation_lost": "Negation lost", "negation_added": "Negation added",
          "other_word_order": "Other word order than the reference", "sentence_missing": "Sentence missing",
          "english_left": "English words left", "too_short": "Much too short", "too_long": "Much too long",
          "repetition": "Repetition", "far_meaning": "Meaning far from the source"}
TYPES = {"meaning": "Meaning", "grammar": "Grammar", "terminology": "Terminology", "name": "Named entity", "word_order": "Word order",
         "omission": "Omission", "negation": "Negation", "untranslated": "Left in English"}
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.axisbelow": True})


def finish(fig, name):
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=11, fontweight="bold", pad=12)


def rows_of_dots(ax, labels, series, text):
    """One row per label. series: {name: [(value, low, high), ...]}. Labels sit after the end of the interval."""
    step = 0.52 / max(1, len(series) - 1)
    for k, (name, values) in enumerate(series.items()):
        for i, (v, low, high) in enumerate(values):
            y = len(labels) - 1 - i + 0.26 - k * step
            ax.plot([low, high], [y, y], color=COLOR[name], linewidth=2, solid_capstyle="round")
            ax.plot(v, y, "o", color=COLOR[name], markersize=8, markeredgecolor="white", markeredgewidth=1.2,
                    label=NAME[name] if i == 0 else None)
            ax.annotate(text(v), (high, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(labels))[::-1], labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)


def scores(metrics):
    names = {"aligned": "Main score", "all_pairs": "With badly aligned pairs", "same_typography": "One style of quotes and dashes"}
    names |= {k: "Main score, " + k.split(": ")[1] for k in metrics["views"] if k.startswith("length")}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True, layout="constrained")
    for ax, metric, label in zip(axes, ("bleu", "chrf"), ("BLEU", "chrF")):
        series = {m: [(v[m][metric]["score"], *v[m][metric]["interval"]) for v in (metrics["views"][n] for n in names)]
                  for m in ("main", "second")}
        rows_of_dots(ax, [f"{t} ({metrics['views'][n]['sentences']:,})" for n, t in names.items()], series, lambda v: f"{v:.1f}")
        ax.set_xlabel(f"Corpus {label} (line: 95% interval)")
        title(ax, label)
        ax.margins(x=0.12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper left", ncols=2, frameon=False)
    finish(fig, "scores.png")


def checks(data):
    """Two panels, because two problems of the second model would flatten everything else."""
    big = ["handle_or_link_changed", "characters_dropped"]
    small = sorted((k for k in CHECKS if k not in big and max(data["checks"][k][s]["rate"] for s in COLOR) >= 0.01),
                   key=lambda k: -max(data["checks"][k][s]["rate"] for s in COLOR))
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), layout="constrained", height_ratios=[len(big), len(small)])
    for ax, order, text in zip(axes, (big, small), ("Characters that the second model cannot write", "The other checks (another scale)")):
        series = {s: [(100 * data["checks"][k][s]["rate"], *(100 * x for x in data["checks"][k][s]["interval"])) for k in order]
                  for s in COLOR}
        rows_of_dots(ax, [f"{CHECKS[k]} ({data['checks'][k]['sentences_checked']:,})" for k in order], series, lambda v: f"{v:.1f}%")
        ax.margins(x=0.08)
        title(ax, text)
    axes[1].set_xlabel("Flagged, % of the sentences where the check applies (their number is in brackets)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=3, frameon=False)
    finish(fig, "checks.png")


def reading(data):
    s = data["summary"]
    order = sorted(TYPES, key=lambda k: -s["main"]["by_type"][k]["texts"])
    series = {m: [(s[m]["by_type"][k]["texts"], *(100 * x for x in s[m]["by_type"][k]["interval"])) for k in order] for m in ("main", "second")}
    fig, ax = plt.subplots(figsize=(8.5, 5), layout="constrained")
    rows_of_dots(ax, [TYPES[k] for k in order], series, lambda v: f"{v:.0f}")
    ax.set_xlabel("Translations with this error, out of 100 (line: 95% interval)")
    title(ax, "Automatic reading of 100 random sentences: error types")
    ax.legend(loc="lower right", frameon=False)
    finish(fig, "reading.png")


def metric_limits(data):
    """chrF of each read translation, by what the reading found."""
    groups = {"No error found": lambda e: not e, "Only small errors": lambda e: e and all(x["severity"] == "minor" for x in e),
              "At least one serious error": lambda e: any(x["severity"] == "major" for x in e)}
    fig, ax = plt.subplots(figsize=(8.5, 3.6), layout="constrained")
    rng = np.random.default_rng(0)
    for i, (label, test) in enumerate(groups.items()):
        y0 = len(groups) - 1 - i
        for m, shift in (("main", 0.16), ("second", -0.16)):
            v = np.array([t[m]["chrf"] for t in data["rows"] if test(t[m]["errors"])])
            ax.plot(v, y0 + shift + rng.uniform(-0.09, 0.09, len(v)), "o", color=COLOR[m], markersize=6, alpha=0.75,
                    markeredgecolor="white", markeredgewidth=0.7, label=NAME[m] if i == 0 else None)
            if len(v):
                ax.plot([np.median(v)] * 2, [y0 + shift - 0.14, y0 + shift + 0.14], color=INK, linewidth=2)
    ax.set_yticks(range(len(groups))[::-1], list(groups))
    ax.tick_params(length=0)
    ax.set_xlim(0, 101)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("chrF of the single sentence (black line: median)")
    title(ax, "Sentences with a serious error can score as high as good ones")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower left", ncols=2, frameon=False)
    finish(fig, "metric_limits.png")


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    scores(read_json(RESULTS / "metrics.json"))
    checks(read_json(RESULTS / "checks.json"))
    reading(read_json(RESULTS / "reading.json"))
    metric_limits(read_json(RESULTS / "reading.json"))
    print("Charts saved in", FIGURES.relative_to(ROOT))
