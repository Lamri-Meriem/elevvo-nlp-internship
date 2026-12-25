"""Charts, each with a takeaway:  python -m src.v2.charts review_cost|hard_cases|final_test "takeaway" """
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.charts import BLUE, INK, MUTED, ORANGE, style
from src.data import ROOT

FOLDER = ROOT / "reports" / "v2"
NAMES = {"length_only@rule90": "Length only", "not_copied_rule@rule90": "Not-copied rule",
         "tfidf_answer_only@rule90": "TF-IDF, answer only",
         "tfidf_classifier@rule70": "TF-IDF classifier, 70% rule",
         "tfidf_classifier@rule90": "TF-IDF classifier, 90% rule",
         "nli_question_answer@rule90": "NLI, version 1 input", "nli_template@rule90": "NLI, template",
         "combined_copying@rule90": "TF-IDF + copying",
         "combined_copying_nli@rule90": "TF-IDF + copying + NLI"}


def review_cost(title):
    """One dot per model and view. Models that cannot reach 90% precision are left out."""
    models = json.loads((FOLDER / "validation.json").read_text())["models"]
    shown = [m for m in NAMES if "cost10" in models.get(m, {}).get("all", {})
             and not m.startswith("nli")]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 1.3 + 0.42 * len(shown)), sharey=True)
    for ax, view, name in ((axes[0], "all", "All records"), (axes[1], "hard", "Hard cases")):
        for y, model in enumerate(reversed(shown)):
            m = models[model][view]
            ax.plot(m["ci"]["cost10"], [y, y], color=BLUE, lw=2)
            ax.plot(m["cost10"], y, "o", color=BLUE, ms=8, mec="white")
            ax.text(1.02, y, f"{m['cost10']:,.0f}", transform=ax.get_yaxis_transform(),
                    va="center", color=INK, fontsize=9)
        ax.set_title(f"{name} ({m['records']:,})", loc="left", fontsize=10, color=INK)
        ax.set_xlim(left=0)
        ax.set_xlabel("Review cost, with 95% interval (lower is better)", color=MUTED, fontsize=9)
        style(ax)
    axes[0].set_yticks(range(len(shown)), [NAMES[m] for m in reversed(shown)], color=INK)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=INK)
    fig.tight_layout(w_pad=3)
    (FOLDER / "figures").mkdir(exist_ok=True)
    fig.savefig(FOLDER / "figures" / "validation_review_cost.png", dpi=150, bbox_inches="tight")


def hard_cases(title):
    """Idea 4: MiniCheck and the other models on the two hard checks."""
    data = json.loads((FOLDER / "idea4.json").read_text())
    names = {"minicheck": "MiniCheck", "nli_template": "Small NLI", "tfidf_classifier": "TF-IDF classifier",
             "length_only": "Length only", "not_copied_rule": "Not-copied rule"}
    copied = lambda part, m: (data[part][m]["copied"]["auroc"], data[part][m]["copied"]["ci"]["auroc"])
    short = lambda part, m: (data[part][m]["balanced_auroc"], data[part][m]["ci"])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), sharey=True)
    for ax, name, get, parts, label in (
            (axes[0], "Copied wrong answers", copied, ("train_hard", "validation"), "AUROC"),
            (axes[1], "Short yes/no check", short, ("train_short", "validation_short"), "Balanced AUROC")):
        for y, model in enumerate(reversed(names)):
            for shift, part, color, marker in ((0.15, parts[0], BLUE, "o"), (-0.15, parts[1], ORANGE, "D")):
                value, ci = get(part, model)
                ax.plot(ci, [y + shift] * 2, color=color, lw=2)
                ax.plot(value, y + shift, marker, color=color, ms=8, mec="white")
                ax.text(1.02, y + shift, f"{value:.2f}", transform=ax.get_yaxis_transform(),
                        va="center", color=INK, fontsize=9)
        ax.axvline(0.5, color=MUTED, lw=1, ls="--", zorder=0)
        ax.set_title(name, loc="left", fontsize=10, color=INK)
        ax.set_xlim(0.38, 0.9)
        ax.set_xlabel(f"{label}, with 95% interval (dashed line: guessing)", color=MUTED, fontsize=9)
        style(ax)
    axes[0].set_yticks(range(len(names)), list(reversed(names.values())), color=INK)
    handles = [plt.Line2D([], [], color=BLUE, marker="o", label="Training hard cases (35 copied, 137 short)"),
               plt.Line2D([], [], color=ORANGE, marker="D", label="Validation (19 copied, 49 short)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False, fontsize=9)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=INK)
    fig.tight_layout(w_pad=3)
    fig.savefig(FOLDER / "figures" / "idea4_hard_cases.png", dpi=150, bbox_inches="tight")


def final_test(title):
    """The single run on the new test set. Log scale, because the costs differ so much."""
    models = json.loads((FOLDER / "final_test.json").read_text())["models"]
    names = {"not_copied_rule": "Not-copied rule (version 2)",
             "tfidf_classifier@rule90": "TF-IDF classifier, 90% rule",
             "tfidf_classifier@rule70": "TF-IDF classifier, 70% rule\n(version 1's recipe)",
             "minicheck": "MiniCheck", "nli_template": "Small NLI"}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, view, name in ((axes[0], "all", "All records"), (axes[1], "hard", "Hard cases")):
        for y, model in enumerate(reversed(names)):
            m = models[model][view]
            ax.plot(m["ci"]["cost10"], [y, y], color=BLUE, lw=2)
            ax.plot(m["cost10"], y, "o", color=BLUE, ms=8, mec="white")
            ax.text(1.02, y, f"{m['cost10']:,.0f}", transform=ax.get_yaxis_transform(),
                    va="center", color=INK, fontsize=9)
        ax.set_xscale("log")
        ax.set_xlim(50, 20000)
        ax.set_xticks([100, 1000, 10000], ["100", "1,000", "10,000"])
        ax.minorticks_off()
        ax.set_title(f"{name} ({m['records']:,})", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Review cost, with 95% interval (lower is better).\nEach gridline is 10 times more.",
                      color=MUTED, fontsize=9)
        style(ax)
    axes[0].set_yticks(range(len(names)), list(reversed(names.values())), color=INK)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=INK)
    fig.tight_layout(w_pad=3)
    fig.savefig(FOLDER / "figures" / "final_test_review_cost.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    {"review_cost": review_cost, "hard_cases": hard_cases, "final_test": final_test}[sys.argv[1]](sys.argv[2])
