"""Charts for the README, made only from the saved results.

    python -m src.charts
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import RESULTS, ROOT, read_json  # noqa: E402

FIGURES = ROOT / "reports" / "figures"
BLUE, ORANGE, GRAY, INK, SOFT, GRID = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666", "#e6e6e6"
METRICS = {"rouge1": "ROUGE-1", "rouge2": "ROUGE-2", "rougeLsum": "ROUGE-Lsum"}
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.axisbelow": True})


def finish(fig, name):
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def dots(ax, labels, series, text):
    """One row per label. series: [(name, color, [(value, low, high), ...]), ...]. The line is the 95% interval."""
    step = 0.4 / max(1, len(series) - 1)
    for k, (name, color, values) in enumerate(series):
        for i, (v, low, high) in enumerate(values):
            y = len(labels) - 1 - i + (0.2 - k * step if len(series) > 1 else 0)
            ax.plot([low, high], [y, y], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(v, y, "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=1.2, label=name if i == 0 else None)
            ax.annotate(text(v), (max(v, high), y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(labels))[::-1], labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.margins(x=0.14)


def point(cell):
    return cell["score"], *cell["interval"]


def score_panels(view, names, color, file, xlabel):
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.42 * len(names) + 1.5), sharey=True, layout="constrained")
    for ax, (m, title) in zip(axes, METRICS.items()):
        for i, (s, label) in enumerate(names.items()):
            y, (v, low, high) = len(names) - 1 - i, point(view["scores"][s][m])
            ax.plot([low, high], [y, y], color=color(s), linewidth=2, solid_capstyle="round")
            ax.plot(v, y, "o", color=color(s), markersize=8, markeredgecolor="white", markeredgewidth=1.2)
            ax.annotate(f"{v:.1f}", (high, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
        ax.set_yticks(range(len(names))[::-1], list(names.values()))
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_xlim(left=0)
        ax.margins(x=0.14)
        ax.tick_params(length=0)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=8)
    fig.supxlabel(xlabel, fontsize=10, color=SOFT)
    finish(fig, file)


def scores(metrics):
    names = {"oracle": "Oracle (knows the reference)", "bart": "BART", "lead3": "First 3 sentences", "textrank": "TextRank, 3 sentences",
             "random3": "3 random sentences", "wrong_reference": "Reference of another article"}
    view = metrics["views"]["all"]
    score_panels(view, names, lambda s: BLUE if s == "bart" else ORANGE if s == "lead3" else GRAY, "scores.png",
                 f"Mean F1 x 100 on {view['texts']:,} articles (line: 95% interval)")


def truncation(metrics):
    t = metrics["truncation"]["same_articles_other_inputs"]
    names = {"first_512": "First 512 tokens", "first_256": "First 256 tokens", "whole_article": "Central sentences of the\nwhole article (TextRank)"}
    fig, ax = plt.subplots(figsize=(8.5, 3.2), layout="constrained")
    dots(ax, list(names.values()), [(METRICS[m], c, [point(t["minus_bart"][s][m]) for s in names])
                                   for m, c in (("rouge2", BLUE), ("rougeLsum", ORANGE))], lambda v: f"{v:+.1f}")
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_xlabel(f"Points compared with the normal input, the first 1,024 tokens ({t['texts']:,} cut articles, line: 95% interval)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper left", ncols=2, frameon=False)
    finish(fig, "truncation.png")


def facts(checks):
    names = {"number_not_in_article": "A number that is not in the article", "name_not_in_article": "A name word that is not in the article",
             "name_new_combination": "Two names never side by side in the article", "notice": "A site notice, such as “Click here”"}
    fig, ax = plt.subplots(figsize=(8.5, 3.6), layout="constrained")
    dots(ax, list(names.values()), [(label, c, [(100 * checks["flags"][s][k]["rate"], *(100 * x for x in checks["flags"][s][k]["interval"]))
                                               for k in names]) for s, label, c in (("bart", "BART", BLUE), ("reference", "Human summary", GRAY))],
         lambda v: f"{v:.1f}%")
    ax.set_xlim(left=0)
    ax.set_xlabel(f"Summaries with at least one flag, % of {checks['summaries']:,} (line: 95% interval)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper left", ncols=2, frameon=False)
    finish(fig, "facts.png")


def billsum(data):
    names = {"after": "After fine-tuning", "before_long": "Before, forced to write more", "before": "Before fine-tuning",
             "lead_same_length": "First sentences, same length", "textrank_same_length": "TextRank, same length", "lead3": "First 3 sentences"}
    view = data["views"]["all"]
    score_panels(view, names, lambda s: BLUE if s == "after" else ORANGE if s.startswith("before") else GRAY, "billsum.png",
                 f"Mean F1 x 100 on {view['texts']:,} US bills (line: 95% interval)")


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    scores(read_json(RESULTS / "metrics.json"))
    truncation(read_json(RESULTS / "metrics.json"))
    facts(read_json(RESULTS / "checks.json"))
    if (RESULTS / "billsum.json").exists():
        billsum(read_json(RESULTS / "billsum.json"))
    print("Charts saved in", FIGURES.relative_to(ROOT))
