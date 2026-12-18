from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

script_parent = Path(__file__).resolve().parent
base_cd = script_parent.parent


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


def plot(highlight_langs: set[str] | None = None):
    results_df = pd.read_csv(base_cd / "results" / "results.csv")
    viz_dir = base_cd / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)

    groups = [
        ("eagle1", results_df[results_df["Name"].str.contains("Eagle eagle 1 2000 greedy ", case=False, na=False)]),
        ("conservative", results_df[results_df["Name"].str.contains("Eagle greedy conservative 2000 ", case=False, na=False)]),
        ("shallow_wide", results_df[results_df["Name"].str.contains("Eagle greedy wide shallow 2000 ", case=False, na=False)]),
    ]

    apply_ggplot2_style()
    highlight_set = {lang.lower() for lang in highlight_langs} if highlight_langs else None

    for label, element in groups:
        if element.empty:
            continue

        element = element.copy()

        table_df = pd.DataFrame({
            "Language Code": element["language_code"],
            "BLEU": element["bleu"],
            "Chrf2": element["chrf2"],
            "Eval loss": element["eval/loss"],
            "Train loss": element["train/loss"],
            "Speed up factor": element["spec_dec/speed_up_factor"],
            "Tokens per second": element["spec_dec/toks_per_sec"],
            "Acceptance rate": element["spec_dec/acceptance_rate"],
            "Average acceptance rate": element["mean_accepted_tokens"],
            "Time per token": element["sentence/time_per_token"],
        })
        table_df.to_latex(
            viz_dir / f"{label}_results_table.tex",
            index=False,
            multicolumn=True,
            multicolumn_format="c",
            float_format="%.3f",
        )

        pos_cols = [
            "acceptance_rate_pos_1",
            "acceptance_rate_pos_2",
            "acceptance_rate_pos_3",
            "acceptance_rate_pos_4",
        ]
        positions = [1, 2, 3, 4]

        plot_df = element[["Name", "language_code", *pos_cols]].sort_values("language_code")
        rows = list(plot_df.iterrows())
        n_lines = len(rows)

        if n_lines <= 20:
            cmap = plt.get_cmap("tab20", max(n_lines, 1))
            colors = [cmap(i) for i in range(n_lines)]
        else:
            cmap = plt.get_cmap("turbo")
            colors = [cmap(x) for x in np.linspace(0.08, 0.92, n_lines)]

        linestyles = ["-", "--", "-.", ":"]
        markers = ["o", "s", "^", "D", "v", "P", "X"]

        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        for idx, (_, row) in enumerate(rows):
            lang = str(row["language_code"])
            ys = [pd.to_numeric(row[c], errors="coerce") for c in pos_cols]
            is_highlighted = highlight_set is None or lang.lower() in highlight_set

            ax.plot(
                positions,
                ys,
                color=colors[idx] if is_highlighted else "#9E9E9E",
                linestyle=linestyles[idx % len(linestyles)] if is_highlighted else "-",
                marker=markers[idx % len(markers)] if is_highlighted else None,
                markersize=5,
                linewidth=2.6 if (highlight_set is not None and is_highlighted) else (1.8 if is_highlighted else 1.0),
                alpha=0.95 if is_highlighted else 0.22,
                zorder=4 if (highlight_set is not None and is_highlighted) else (3 if is_highlighted else 1),
                label=lang if is_highlighted else "_nolegend_",
            )

        ax.set_xticks(positions)
        ax.set_xticklabels([f"pos_{p}" for p in positions])
        ax.set(
            xlabel="Draft Position",
            ylabel="Acceptance Rate",
            title=f"Acceptance Rates Across Draft Positions ({label})",
        )
        style_r_axis(ax)
        ax.legend(
            title="Language",
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            ncol=2 if n_lines > 10 else 1,
            fontsize=8,
        )
        fig.savefig(viz_dir / f"{label}_line_graph.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        time_cols = [
            "avg_time_per_sentence",
            "median_time_per_sentence",
            "avg_time_per_token",
            "sentence/time_per_token",
            "spec_dec/avg_draft_time_ms",
        ]
        for c in time_cols:
            element[c] = pd.to_numeric(element[c], errors="coerce")

        langs = sorted(element["language_code"].dropna().unique())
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
            sub = element[element["language_code"] == lang]
            avg_vals = sub["avg_time_per_sentence"].dropna()
            med_vals = sub["median_time_per_sentence"].dropna()
            if not avg_vals.empty and not med_vals.empty:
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
            sub = element[element["language_code"] == lang]
            avg_t = sub["avg_time_per_token"].dropna()
            sent_t = sub["sentence/time_per_token"].dropna()
            if not avg_t.empty and not sent_t.empty:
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
            sub = element[element["language_code"] == lang]
            d_vals = sub["spec_dec/avg_draft_time_ms"].dropna()
            if not d_vals.empty:
                ax.plot([d_vals.min(), d_vals.max()], [i, i], color="#7F7F7F", linewidth=1.8, zorder=2)
                ax.scatter([d_vals.min()], [i], color="#619CFF", s=40, label="min run" if i == 0 else "", zorder=3)
                ax.scatter([d_vals.max()], [i], color="#00BA38", s=40, label="max run" if i == 0 else "", zorder=4)
        ax.set_title("Draft Step Time (ms / iter)")
        ax.set_xlabel("Milliseconds")
        ax.legend(loc="lower right", fontsize=8)
        style_r(ax)

        fig.suptitle("Timing Dumbbell Plots by Language (Faceted by Unit)", x=0.012, ha="left", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(viz_dir / f"{label}_timing_dumbbell_faceted.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    plot()
