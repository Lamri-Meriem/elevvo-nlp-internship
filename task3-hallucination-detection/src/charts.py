"""Draws charts from the saved results:  python -m src.charts"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import ROOT

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
NAMES = {
    "flag_everything": "Flag everything", "length_only": "Length only",
    "full_stop_rule": "Full-stop rule", "not_copied_rule": "Not-copied rule",
    "tfidf_similarity": "TF-IDF similarity", "tfidf_classifier": "TF-IDF classifier",
    "tfidf_answer_only": "TF-IDF, answer only", "nli_answer": "NLI, answer only as input",
    "nli_question_answer": "NLI, whole evidence",
    "nli_sentences": "NLI, sentence by sentence"}


def results(name):
    return json.loads((ROOT / "reports" / "results" / f"{name}.json").read_text())


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(ROOT / "reports" / "figures" / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def auroc_by_view(split, models, filename, title):
    """One row per model: full view against similar length without the full stop."""
    data = results(split)
    fig, ax = plt.subplots(figsize=(8.5, 1.4 + 0.55 * len(models)))
    for y, model in enumerate(reversed(models)):
        shown = data[model]["rule"] or data[model]["best_f1"]
        for shift, view, color, marker in ((0.14, "full", BLUE, "o"),
                                           (-0.14, "similar_length_no_stop", ORANGE, "D")):
            m = shown[view]
            ax.plot(m["ci"]["auroc"], [y + shift] * 2, color=color, lw=2)
            ax.plot(m["auroc"], y + shift, marker, color=color, ms=8, mec="white")
            ax.text(1.03, y + shift, f"{m['auroc']:.2f}", va="center", color=INK, fontsize=9)
    ax.axvline(0.5, color=MUTED, lw=1, ls="--")
    ax.text(0.5, len(models) - 0.45, "no skill", ha="center", color=MUTED, fontsize=9,
            bbox={"color": "white", "pad": 1})
    ax.set_yticks(range(len(models)), [NAMES[m] for m in reversed(models)], color=INK)
    ax.set_xlim(0.35, 1.1)
    ax.set_ylim(-0.6, len(models) - 0.2)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("AUROC, with 95% interval", color=MUTED)
    style(ax)
    n = shown["similar_length_no_stop"]["records"]
    handles = [plt.Line2D([], [], color=BLUE, marker="o", label=f"All {shown['full']['records']:,} {split} records"),
               plt.Line2D([], [], color=ORANGE, marker="D", label=f"{n} similar-length records, final full stop removed")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.1, -0.09), ncol=2, frameon=False, fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=14)
    save(fig, filename)


def errors_by_length(filename, title):
    """False alarms and misses for the final model and NLI, by answer length."""
    data = results("errors")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, kind, name in ((axes[0], "false_alarms", "Right answers flagged by mistake"),
                           (axes[1], "misses", "Hallucinated answers missed")):
        for model, color, marker, shift in (("tfidf_classifier", BLUE, "o", -0.12),
                                            ("nli_question_answer", ORANGE, "D", 0.12)):
            table = data[model]["by_answer_words"]
            for x, bins in enumerate(table.values()):
                m = bins.get(kind)
                ax.plot([x + shift] * 2, [100 * v for v in m["ci"]], color=color, lw=2)
                ax.plot(x + shift, 100 * m["rate"], marker, color=color, ms=8, mec="white")
        ax.set_xticks(range(len(table)), [f"{k}\nn={v[kind]['n']}" for k, v in table.items()], fontsize=9)
        ax.set_title(name, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Words in the answer", color=MUTED)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(colors=MUTED, length=0)
        ax.grid(axis="y", color="#eeeeee")
        ax.set_axisbelow(True)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("% of answers, with 95% interval", color=MUTED)
    handles = [plt.Line2D([], [], color=BLUE, marker="o", label="TF-IDF classifier"),
               plt.Line2D([], [], color=ORANGE, marker="D", label="NLI, whole evidence")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    fig.suptitle(title, x=0.07, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    save(fig, filename)


def main():
    auroc_by_view("validation", ["length_only", "full_stop_rule", "not_copied_rule",
                                 "tfidf_similarity", "tfidf_classifier"], "phase5_baselines",
                  "Length and punctuation lose their skill on similar-length records; copying does not")
    models = ["length_only", "full_stop_rule", "not_copied_rule", "tfidf_answer_only",
              "tfidf_classifier", "nli_question_answer", "nli_sentences"]
    if "nli_sentences" in results("validation"):
        auroc_by_view("validation", models, "phase6_models",
                      "NLI scores far below word matching on this data")
    errors_by_length("phase7_errors_by_answer_length",
                     "The TF-IDF classifier flags longer right answers; NLI misses at every length")
    if (ROOT / "reports" / "results" / "test.json").exists():
        auroc_by_view("test", models, "phase8_test",
                      "On the test set too, NLI scores far below word matching")


if __name__ == "__main__":
    main()
