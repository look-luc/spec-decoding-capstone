from pathlib import Path

import matplotlib.plyplot as plt
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd


def apply_ggplot2_style() -> None:
    """Style Matplotlib figures to closely match R's ggplot2 (theme_gray / classic R look)."""
    plt.rcParams.update({
        # Font family: R defaults to sans-serif (Helvetica/Arial/Liberation Sans)
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 10.5,
        "font.weight": "normal",

        # Axes & titles: ggplot2 left-aligns titles and uses light grey plot/panel backgrounds
        "figure.facecolor": "white",
        "axes.facecolor": "#EBEBEB",       # classic ggplot2 panel grey
        "axes.edgecolor": "none",          # ggplot2 has no dark axis box by default
        "axes.linewidth": 0.8,
        "axes.titlelocation": "left",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "axes.labelsize": 10.5,
        "axes.labelweight": "normal",
        "axes.labelpad": 6,

        # Grid: white major and minor gridlines over grey panel (ggplot2 signature)
        "axes.grid": True,
        "axes.grid.axis": "both",
        "grid.color": "white",
        "grid.linestyle": "-",
        "grid.linewidth": 1.1,
        "grid.alpha": 1.0,
        "axes.axisbelow": True,

        # Ticks: subtle outward/clean ticks, no heavy borders
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,

        # Legend: clean, borderless or light background, title above items
        "legend.frameon": True,
        "legend.facecolor": "#EBEBEB",
        "legend.edgecolor": "white",
        "legend.framealpha": 0.9,
        "legend.fontsize": 9,
        "legend.title_fontsize": 9.5,

        # Saving
        "savefig.facecolor": "white",
        "savefig.edgecolor": "none",
    })


def style_r_axis(ax: plt.Axes, minor_grid: bool = True) -> None:
    """Apply R/ggplot2-style spines, minor gridlines, and tick spacing."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    if minor_grid:
        ax.minorticks_on()
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=0.55, alpha=0.85)

    ax.tick_params(which="major", top=False, right=False)
    ax.margins(x=0.05, y=0.05)

def plot():
    df = pd.read_csv("./results/result.csv")

    eagle1_ds = df[df['name'].str.contains('Eagle eagle 1 2000 greedy ', case=False, na=False)]
    conservative_ds  = df[df['name'].str.contains('Eagle greedy conservative 2000 ', case=False, na=False)]
    shallow_wide_ds  = df[df['name'].str.contains('Eagle greedy wide shallow 2000 ', case=False, na=False)]

    for element in [eagle1_ds, conservative_ds, shallow_wide_ds]:
        results = {
            "Language Code" : element["language_code"],
            "BLEU" : element["bleu"],
            "Chrf2" : element["chrf2"],
            "Eval loss" : element["eval/loss"],
            "Train loss" : element["train/loss"],
            "Speed up factor" : element["spec_dec/speed_up_factor"],
            "Tokens per second" : element["spec_dec/toks_per_sec"],
            "Acceptance rate" : element["spec_dec/acceptance_rate"],
            "Average acceptance rate" : element["mean_accepted_tokens"],
            "Time per token" : element["sentence/time_per_token"]
        }

        df = pd.DataFrame(results)
        df.to_latex(
            f"viz/{element['name'][:-3]}_results_table.tex",
            index=False,
            multicolumn=True,
            multicolumn_format="c",  # 'c' for center, 'l' for left, 'r' for right
            float_format="%.3f",
            booktabs=True,
        )

        pos_cols = [
            "acceptance_rate_pos_1",
            "acceptance_rate_pos_2",
            "acceptance_rate_pos_3",
            "acceptance_rate_pos_4",
        ]
        positions = [1, 2, 3, 4]

        # Polars example (or use pandas df[pos_cols] if element is a DataFrame)
        sub = element.select(["Name", "language_code", *pos_cols])

        fig, ax = plt.subplots(figsize=(8, 5))
        for row in sub.iter_rows(named=True):
            ys = [row[c] for c in pos_cols]
            ax.plot(positions, ys, marker="o", alpha=0.7, label=row["Name"])

        ax.set_xticks(positions)
        ax.set_xticklabels([f"pos_{p}" for p in positions])
        ax.set(
            xlabel="Draft Position",
            ylabel="Acceptance Rate",
            title="Acceptance Rates Across Draft Positions",
        )
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        fig.savefig(f"viz/{element['name'][:-3]}_line_graph.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans", "Liberation Sans"],
            "axes.facecolor": "#EBEBEB",
            "axes.edgecolor": "none",
            "axes.titlelocation": "left",
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": "white",
            "grid.linewidth": 1.0,
            "axes.axisbelow": True,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": True,
            "legend.facecolor": "#EBEBEB",
            "legend.edgecolor": "white",
        })

        time_cols = [
            "avg_time_per_sentence",
            "median_time_per_sentence",
            "avg_time_per_token",
            "sentence/time_per_token",
            "spec_dec/avg_draft_time_ms",
        ]
        for c in time_cols:
            element[c] = pd.to_numeric(element[c], errors="coerce")

        langs = sorted(df["language_code"].dropna().unique())
        y_pos = np.arange(len(langs))

        fig, axes = plt.subplots(1, 3, figsize=(15, 7.2), sharey=True)
        fig.patch.set_facecolor("white")


        def style_r(ax):
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.minorticks_on()
            ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(2))
            ax.tick_params(which="minor", bottom=False, left=False)
            ax.tick_params(which="major", top=False, right=False)
            ax.grid(which="minor", color="white", linewidth=0.5, alpha=0.85)


        # Panel 1: Sentence latency
        ax = axes[0]
        for i, lang in enumerate(langs):
            sub = df[df["language_code"] == lang]
            avg_vals = sub["avg_time_per_sentence"].dropna()
            med_vals = sub["median_time_per_sentence"].dropna()
            ax.plot(
                [min(avg_vals.min(), med_vals.min()), max(avg_vals.max(), med_vals.max())],
                [i, i],
                color="#7F7F7F",
                linewidth=1.6,
                zorder=2,
            )
            ax.scatter(
                avg_vals, np.full(len(avg_vals), i),
                color="#F8766D", s=34, alpha=0.85,
                label="avg_time_per_sentence" if i == 0 else "", zorder=3,
            )
            ax.scatter(
                med_vals, np.full(len(med_vals), i),
                color="#00BFC4", s=34, alpha=0.85,
                label="median_time_per_sentence" if i == 0 else "", zorder=4,
            )
        ax.set_title("Sentence Latency (s / sent)")
        ax.set_xlabel("Seconds per sentence")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(langs)
        ax.invert_yaxis()
        ax.legend(loc="lower right", fontsize=8)
        style_r(ax)

        # Panel 2: Token latency
        ax = axes[1]
        for i, lang in enumerate(langs):
            sub = df[df["language_code"] == lang]
            avg_t = sub["avg_time_per_token"].dropna()
            sent_t = sub["sentence/time_per_token"].dropna()
            ax.plot(
                [min(avg_t.min(), sent_t.min()), max(avg_t.max(), sent_t.max())],
                [i, i],
                color="#7F7F7F",
                linewidth=1.6,
                zorder=2,
            )
            ax.scatter(
                avg_t, np.full(len(avg_t), i),
                color="#0072B2", s=34, alpha=0.85,
                label="avg_time_per_token" if i == 0 else "", zorder=3,
            )
            ax.scatter(
                sent_t, np.full(len(sent_t), i),
                color="#D55E00", marker="^", s=36, alpha=0.85,
                label="sentence/time_per_token (1 sample)" if i == 0 else "", zorder=4,
            )
        ax.set_title("Token Latency (s / token)")
        ax.set_xlabel("Seconds per token")
        ax.legend(loc="lower right", fontsize=8)
        style_r(ax)

        # Panel 3: Draft step time (ms)
        ax = axes[2]
        for i, lang in enumerate(langs):
            sub = df[df["language_code"] == lang]
            d_vals = sub["spec_dec/avg_draft_time_ms"].dropna()
            ax.plot([d_vals.min(), d_vals.max()], [i, i], color="#7F7F7F", linewidth=1.8, zorder=2)
            ax.scatter([d_vals.min()], [i], color="#619CFF", s=40, label="min run" if i == 0 else "", zorder=3)
            ax.scatter([d_vals.max()], [i], color="#00BA38", s=40, label="max run" if i == 0 else "", zorder=4)
        ax.set_title("Draft Step Time (ms / iter)")
        ax.set_xlabel("Milliseconds")
        ax.legend(loc="lower right", fontsize=8)
        style_r(ax)

        fig.suptitle("Timing Dumbbell Plots by Language (Faceted by Unit)", x=0.012, ha="left", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(f"viz/{element['name'][:-3]}_timing_dumbbell_faceted.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
