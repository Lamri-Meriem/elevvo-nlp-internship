"""Charts for the README, made only from the saved results.

    python -m src.charts
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import ROOT, read_json  # noqa: E402

RESULTS, FIGURES = ROOT / "reports" / "results", ROOT / "reports" / "figures"
BLUE, ORANGE, AQUA, GRAY, INK, SOFT, GRID = "#257de0", "#f47230", "#00b894", "#b9b9b9", "#191919", "#666666", "#e6e6e6"
NAMES = {"together": "All in one cluster", "exact": "Exact string", "edit_distance": "Edit distance",
         "word_overlap": "Word overlap", "general_mention_average": "General model",
         "scientific_mention_average": "SPECTER", "general_sentence_average": "General model + sentence",
         "scientific_sentence_average": "SPECTER + sentence", "final": "General model trained on SciCo"}
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


def finish(fig, ax, title, name):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=12)
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bars(ax, labels, values, colors, texts, errors=None):
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, height=0.55, color=colors)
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


def systems():
    r = read_json(RESULTS / "test.json")["systems"]
    names = sorted(NAMES, key=lambda n: r[n]["all"]["f1"])
    fig, ax = plt.subplots(figsize=(8, 4))
    values = [r[n]["all"]["f1"] for n in names]
    bars(ax, [NAMES[n] for n in names], values, [BLUE if n == "final" else GRAY for n in names],
         [f"{v:.2f}" for v in values], [r[n]["all"]["f1_ci"] for n in names])
    ax.set_xlim(0, 1), ax.set_xlabel("Pairwise F1 on test, all pairs (line: 95% interval)")
    finish(fig, ax, "Pairwise F1 of each system on the test set", "test_systems.png")


def wording():
    r = read_json(RESULTS / "test.json")["systems"]
    names = ["exact", "word_overlap", "general_mention_average", "final"]
    views = {"all": ("All pairs", BLUE), "hard_20": ("Hardest 20% of topics", ORANGE), "no_shared_word": ("Pairs with no shared word", AQUA)}
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, (view, (label, color)) in enumerate(views.items()):
        x = [i + (k - 1) * 0.26 for i in range(len(names))]
        v = [r[n][view]["f1"] for n in names]
        ax.bar(x, v, width=0.24, color=color, label=label)
        for a, b in zip(x, v):
            ax.text(a, b + 0.012, f"{b:.2f}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(range(len(names)), [NAMES[n] for n in names])
    ax.tick_params(length=0), ax.grid(axis="y", color=GRID, linewidth=0.8), ax.set_ylim(0, 1)
    ax.set_ylabel("Pairwise F1 on test"), ax.legend(frameon=False, loc="upper left")
    finish(fig, ax, "Pairs with no shared word stay the hardest", "test_wording.png")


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
    finish(fig, ax, "General model: average linkage beats linking every similar pair", "validation_thresholds.png")


def errors():
    c = read_json(RESULTS / "errors_test.json")["counts"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.8), gridspec_kw={"wspace": 0.75})
    for ax, key, title, color in ((axes[0], "false_by_relation", "False merges, by gold relation", ORANGE),
                                  (axes[1], "missed_by_wording", "Missed matches, by wording", BLUE)):
        items = sorted(c[key].items(), key=lambda x: -x[1])
        bars(ax, [k.capitalize() for k, _ in items], [v for _, v in items], color, [f"{v:,}" for _, v in items])
        ax.set_xlabel("Pairs of test mentions")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)
    fig.savefig(FIGURES / "test_errors.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def navigation():
    r = next(v for k, v in read_json(RESULTS / "bonus_test.json").items() if k.startswith("search"))
    r = r["starts with something below"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, a in r.items():
        if name == "differences":
            continue
        control = name.startswith("similar")
        ax.plot(a["papers_opened"], a["recall"], "o", markersize=10, color=ORANGE if control else BLUE,
                markeredgecolor="white", markeredgewidth=1.5, label="No links, closest mentions" if control else "Clusters and links")
        ax.annotate(name, (a["papers_opened"], a["recall"]), xytext=(9, -3), textcoords="offset points", color=INK, fontsize=9)
    seen = dict(zip(*ax.get_legend_handles_labels()[::-1]))
    ax.legend(seen.values(), seen.keys(), frameon=False, loc="lower right")
    ax.set_xlim(0, None), ax.set_ylim(0, 1), ax.margins(x=0.3), ax.grid(color=GRID, linewidth=0.8), ax.tick_params(length=0)
    ax.set_xlabel("Papers opened per search (the cost)"), ax.set_ylabel("Share of the relevant papers found")
    finish(fig, ax, "Search from a concept that has narrower concepts below it", "test_navigation.png")


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    thresholds()
    if (RESULTS / "test.json").exists():
        systems(), wording(), errors(), navigation()
