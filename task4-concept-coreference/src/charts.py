"""Charts for the README, made only from the saved results.

Colours: blue, orange and aqua were checked for colour blindness. Orange and aqua are pale on white,
so every bar and point that uses them also has a written label.

    python -m src.charts
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402

from src.data import ROOT, read_json  # noqa: E402

RESULTS, FIGURES = ROOT / "reports" / "results", ROOT / "reports" / "figures"
BLUE, ORANGE, AQUA, GRAY, INK, SOFT, GRID = "#257de0", "#f47230", "#00b894", "#b9b9b9", "#191919", "#666666", "#e6e6e6"
NAMES = {"together": "All in one cluster", "exact": "Exact string", "edit_distance": "Edit distance",
         "word_overlap": "Word overlap", "general_mention_average": "General model",
         "scientific_mention_average": "SPECTER", "general_sentence_average": "General model + sentence",
         "scientific_sentence_average": "SPECTER + sentence", "final": "General model trained on SciCo"}
# "above" and "below" follow the links all the way, not only one step
RELATIONS = {"parent and child": "One is above the other", "same parent": "Both below a third concept"}
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


def finish(fig, ax, title, name):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=12)
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def rounded_bar(ax, box, color, sideways=True, radius=4):
    """A bar from the baseline with two rounded corners at its end. Set the axis limits first."""
    x, y, w, h = box
    px = lambda axis: abs(np.diff(ax.transData.inverted().transform([(0, 0), (radius * ax.figure.dpi / 96,) * 2])[:, axis])[0])
    rx, ry = min(px(0), w / (1 if sideways else 2)), min(px(1), h / (2 if sideways else 1))
    if sideways:
        points = [(x, y), (x + w - rx, y), (x + w, y), (x + w, y + ry), (x + w, y + h - ry), (x + w, y + h),
                  (x + w - rx, y + h), (x, y + h), (x, y)]
    else:
        points = [(x, y), (x, y + h - ry), (x, y + h), (x + rx, y + h), (x + w - rx, y + h), (x + w, y + h),
                  (x + w, y + h - ry), (x + w, y), (x, y)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO,
             Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(points, codes), facecolor=color, linewidth=0))


def bars(ax, labels, values, colors, texts, errors=None, limit=None):
    y = range(len(labels))[::-1]
    ax.set_xlim(0, limit or max(values) * 1.18), ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.figure.canvas.draw()
    for k, v, c in zip(y, values, colors):
        rounded_bar(ax, (0, k - 0.27, v, 0.54), c)
    for i, (k, v) in enumerate(zip(y, values)):
        end = v
        if errors:
            low, high = errors[i]
            ax.plot([low, high], [k, k], color=INK, linewidth=1.2)
            end = high
        ax.text(end + max(values) * 0.015, k, texts[i], va="center", color=INK)
    ax.set_yticks(list(y), labels)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines["left"].set_visible(False)


def systems(r, split="test"):
    names = sorted((n for n in NAMES if n in r), key=lambda n: -r[n]["all"]["f1"])
    fig, ax = plt.subplots(figsize=(8, 4))
    values = [r[n]["all"]["f1"] for n in names]
    bars(ax, [NAMES[n] for n in names], values, [BLUE if n == "final" else GRAY for n in names],
         [f"{v:.2f}" for v in values], [r[n]["all"]["f1_ci"] for n in names], limit=1)
    ax.set_xlabel(f"Pairwise F1 on {split}, all pairs (line: 95% interval)")
    finish(fig, ax, f"Pairwise F1 of each system on the {split} set", "test_systems.png")


def wording(r, split="test"):
    names = [n for n in ("exact", "word_overlap", "general_mention_average", "final") if n in r]
    views = {"all": ("All pairs", BLUE), "hard_20": ("Hardest 20% of topics", ORANGE),
             "no_shared_word": ("Pairs with no shared word", AQUA)}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.set_xlim(-0.5, len(names) - 0.5), ax.set_ylim(0, 1)
    fig.canvas.draw()
    for k, (view, (label, color)) in enumerate(views.items()):
        for i, n in enumerate(names):
            x, v = i + (k - 1) * 0.165, r[n][view]["f1"]
            rounded_bar(ax, (x - 0.075, 0, 0.15, v), color, sideways=False)
            ax.text(x, v + 0.015, f"{v:.2f}", ha="center", color=INK, fontsize=9)
        ax.plot([], [], "s", color=color, markersize=9, label=label)
    ax.set_xticks(range(len(names)), [NAMES[n].replace(" trained", "\ntrained") for n in names])
    ax.tick_params(length=0), ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_ylabel(f"Pairwise F1 on {split}")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.98), ncols=3, handletextpad=0.3)
    ax.set_title("Pairwise F1 on all pairs and on the harder ones", loc="left", fontsize=11, fontweight="bold", pad=34)
    fig.savefig(FIGURES / "test_wording.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def thresholds():
    r = read_json(RESULTS / "validation.json")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for name, label, color in (("general_mention_average", "Average linkage", BLUE),
                               ("general_mention_connected", "Connected components", ORANGE)):
        c = r[name]["curve"]
        ax.plot([p["threshold"] for p in c], [p["f1"] for p in c], color=color, linewidth=2, label=label)
        best = max(c, key=lambda p: p["f1"])
        ax.plot(best["threshold"], best["f1"], "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{best['f1']:.2f} at {best['threshold']:.2f}", (best["threshold"], best["f1"]), xytext=(0, 9),
                    textcoords="offset points", ha="center", color=INK)
    ax.set_xlim(0.2, 1), ax.set_ylim(0, 0.8), ax.grid(color=GRID, linewidth=0.8), ax.tick_params(length=0)
    ax.set_xlabel("Similarity threshold"), ax.set_ylabel("Pairwise F1 on validation"), ax.legend(frameon=False, loc="upper left")
    finish(fig, ax, "General model, mention only: F1 for each threshold", "validation_thresholds.png")


def errors(c):
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.8), gridspec_kw={"wspace": 0.75})
    for ax, key, title in ((axes[0], "false_by_relation", "False merges, by gold relation"),
                           (axes[1], "missed_by_wording", "Missed matches, by wording")):
        items = sorted(c[key].items(), key=lambda x: -x[1])
        bars(ax, [RELATIONS.get(k, k.capitalize()) for k, _ in items], [v for _, v in items], [BLUE] * len(items), [f"{v:,}" for _, v in items])
        ax.set_xlabel("Pairs of test mentions")
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)
    fig.savefig(FIGURES / "test_errors.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def navigation(r):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, a in r.items():
        if name == "differences":
            continue
        control = name.startswith("similar")
        # the control is a ring around the point it is compared with, because the two almost coincide
        style = dict(markersize=17, markerfacecolor="none", markeredgecolor=ORANGE, markeredgewidth=2.5) if control \
            else dict(markersize=9, color=BLUE)
        ax.plot(a["papers_opened"], a["recall"], "o", linestyle="none", **style,
                label="No links, closest mentions" if control else "Clusters and links")
        # links are named above their point, the control below, because the two can almost touch
        ax.annotate("same cost, no links" if control else name, (a["papers_opened"], a["recall"]), ha="center",
                    xytext=(0, -23 if control else 13), textcoords="offset points", color=INK, fontsize=9)
    seen = dict(zip(*ax.get_legend_handles_labels()[::-1]))
    ax.legend(seen.values(), seen.keys(), frameon=False, loc="lower right", labelspacing=0.9)
    ax.set_xlim(0, max(a["papers_opened"] for n, a in r.items() if n != "differences") * 1.15), ax.set_ylim(0, 1)
    ax.grid(color=GRID, linewidth=0.8), ax.tick_params(length=0)
    ax.set_xlabel("Papers opened per search (the cost)"), ax.set_ylabel("Share of the relevant papers found")
    finish(fig, ax, "Search from a concept that has narrower concepts below it", "test_navigation.png")


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    thresholds()
    if (RESULTS / "test.json").exists():
        results = read_json(RESULTS / "test.json")["systems"]
        systems(results), wording(results)
        errors(read_json(RESULTS / "errors_test.json")["counts"])
        bonus = read_json(RESULTS / "bonus_test.json")
        navigation(next(v for k, v in bonus.items() if k.startswith("search"))["starts with something below"])
