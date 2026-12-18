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
            "viz/results_table.tex",
            index=False,
            multicolumn=True,
            multicolumn_format="c",  # 'c' for center, 'l' for left, 'r' for right
            float_format="%.3f",
            booktabs=True,
        )
