#!/usr/bin/env python3
"""Figure: inflation of random folds and gain of reflectance, by distance to the nearest plot.

Two rows, one column per network (sPlotOpen, Chile):

    a   inflation = R2 under random folds - R2 under spatial blocks, for three nested
        predictor sets
    b   gain of reflectance over position + climate, under spatial blocks and random folds

Points are medians across the response variables of a network (9 in sPlotOpen, 16 in
Chile) and bars are interquartile ranges. R2 is averaged over repeats before the median.

Inputs (results/tables/):
    ladder_by_density_tuned.csv, ladder_gain_by_density_tuned.csv                  Chile
    ladder_by_density_global_tuned.csv, ladder_gain_by_density_global_tuned.csv    sPlotOpen
Outputs:
    results/tables/density_figure_summary.csv
    results/figures/fig_v5_03_density.pdf and .png

Usage:
    python scripts/183_figure_density.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from biodiv import figures as fg                                            # noqa: E402

TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

CLASSES = ["<0.5", "0.5-1", "1-2", "2-5", ">5"]            # km to the nearest plot
NETWORKS = {"sPlotOpen": "_global", "Chile": ""}           # file infix
STEP = "reflectance_over_position_and_climate"
#: series -> (label, colour, marker)
SETS = {"position": ("Position", "#56B4E9", "o"),
        "position+climate": ("Position + climate", "#E69F00", "s"),
        "position+climate+reflectance": ("Position + climate + reflectance", "#009E73", "D")}
PROTOCOLS = {"block": ("Spatial blocks", "#0072B2", "o"),
             "random": ("Random folds", "#D55E00", "^")}


def summary() -> pd.DataFrame:
    """Median and quartiles across response variables, per network, panel, series and class."""
    parts = []
    for network, infix in NETWORKS.items():
        r2 = pd.read_csv(TABLES / f"ladder_by_density{infix}_tuned.csv")
        r2 = r2.groupby(["response", "predictor_set", "density_class"],
                        as_index=False)[["r2_random", "r2_block"]].mean()
        r2 = r2[r2.predictor_set.isin(SETS)]
        parts.append(pd.DataFrame({
            "network": network, "panel": "inflation", "series": r2.predictor_set,
            "response": r2.response, "density_class": r2.density_class,
            "value": r2.r2_random - r2.r2_block}))
        gain = pd.read_csv(TABLES / f"ladder_gain_by_density{infix}_tuned.csv")
        gain = gain[gain.step == STEP]
        parts.append(pd.DataFrame({
            "network": network, "panel": "gain", "series": gain.protocol,
            "response": gain.response, "density_class": gain.density_class,
            "value": gain.gain}))
    values = pd.concat(parts, ignore_index=True)
    out = (values.groupby(["network", "panel", "series", "density_class"]).value
           .agg(median="median", q25=lambda v: v.quantile(0.25),
                q75=lambda v: v.quantile(0.75), n_responses="count").reset_index())
    out["provenance"] = "scripts/183_figure_density.py; median and quartiles across responses"
    return out


def draw(ax, table: pd.DataFrame, series: dict) -> None:
    x = np.arange(len(CLASSES))
    offsets = np.linspace(-0.14, 0.14, len(series))
    ax.axhline(0, color=fg.NEUTRAL["zero"], lw=0.7, zorder=1)
    for dx, (key, (label, colour, marker)) in zip(offsets, series.items()):
        s = table[table.series == key].set_index("density_class").loc[CLASSES]
        ax.vlines(x + dx, s.q25, s.q75, color=colour, lw=1.0, zorder=2)
        ax.plot(x + dx, s["median"], color=colour, marker=marker, ms=4.2, lw=1.1,
                label=label, zorder=3)
    ax.set_xticks(x, CLASSES)
    ax.yaxis.grid(True, color=fg.NEUTRAL["hair"], lw=0.4)
    ax.set_axisbelow(True)


def figure(t: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.6), sharex=True, sharey="row")
    rows = [("inflation", SETS, r"Inflation of $R^2$" "\n(random folds $-$ spatial blocks)"),
            ("gain", PROTOCOLS, r"Gain in $R^2$ from reflectance," "\nover position + climate")]
    for i, (panel, series, ylabel) in enumerate(rows):
        for j, network in enumerate(NETWORKS):
            ax = axes[i, j]
            sub = t[(t.network == network) & (t.panel == panel)]
            draw(ax, sub, series)
            if i == 0:
                ax.set_title(f"{network} ({sub.n_responses.iloc[0]} response variables)",
                             fontsize=7, loc="right", color=fg.NEUTRAL["ink"])
        axes[i, 0].set_ylabel(ylabel)
        fg.panel(axes[i, 0], "ab"[i])
        axes[i, 1].legend(loc="upper right", fontsize=6.5, handletextpad=0.4,
                          borderaxespad=0.3)
    fig.supxlabel("Distance to the nearest plot (km)", fontsize=8, y=0.02)
    fig.subplots_adjust(wspace=0.06, hspace=0.12)
    return fg.save_figure(fig, "fig_v5_03_density", FIGURES, also_png=True)


def main() -> None:
    fg.set_paper_style()
    t = summary()
    t.to_csv(TABLES / "density_figure_summary.csv", index=False)
    print(t.pivot_table(index=["network", "panel", "series"], columns="density_class",
                        values="median")[CLASSES].round(3).to_string())
    print("->", figure(t))


if __name__ == "__main__":
    main()
