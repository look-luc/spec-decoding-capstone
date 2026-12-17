from pathlib import Path

import matplotlib.plyplot as plt
import pandas as pd


def plot():
    df = pd.read_csv("./results/result.csv")

    quantitative_results = {
        "mean"
    }
    eagle1_ds  = df[df['name'].str.contains('Eagle eagle 1 2000 greedy ', case=False, na=False)]
    conservative_ds  = df[df['name'].str.contains('Eagle greedy conservative 2000 ', case=False, na=False)]
    shallow_wide_ds  = df[df['name'].str.contains('Eagle greedy wide shallow 2000 ', case=False, na=False)]
