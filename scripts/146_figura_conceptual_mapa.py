#!/usr/bin/env python3
"""Figura 1, variante con mapa: donde estan las parcelas de las dos escalas, en una sola vista.

La version esquematica (`scripts/143`) muestra la escalera de extensiones como barras de
latitud. Esta la muestra como geografia: el mundo con sPlotOpen, un recuadro sobre Chile, y la
ampliacion con las tres ventanas anidadas. Se gana que el lector vea de una vez lo ralo que es
el muestreo global contra lo denso del chileno --que es la explicacion de varias diferencias
entre los dos estudios-- y se pierde la lectura directa de cuantos grados abarca cada ventana.
Cual sirve mas depende de si el paper enfatiza el diseno o la cobertura; por eso conviven.

Las coordenadas globales no estan en este repo: las produce la otra maquina. Si falta el
archivo, el panel a dibuja el mapa base y lo declara, para poder iterar la maquetacion sin
bloquearse.

Mapa base: Natural Earth 1:110 m, en `data/external/naturalearth_lowres` con su procedencia.

Uso:
    python scripts/146_figura_conceptual_mapa.py
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import ConnectionPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
MUNDO = ROOT / "data" / "external" / "naturalearth_lowres" / "naturalearth_lowres.shp"
GLOBAL = ROOT / "results" / "tables" / "splotopen_coordenadas.csv"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

DPI = 300
DARK, GREY, LAND, SEA = "#333333", "#9A9A9A", "#EDEDED", "white"
COL = {"Global": "#6B4E9B", "National": "#2B5D8C", "Regional": "#4C9F70", "Local": "#D4842A"}
VENTANAS = {"National": (-55.0, -30.6), "Regional": (-44.0, -36.0), "Local": (-41.0, -39.0)}
CHILE = (-77.0, -65.0, -57.0, -29.0)        # lon0, lon1, lat0, lat1
plt.rcParams.update({"font.size": 9, "axes.titlesize": 11})


def mundo() -> gpd.GeoDataFrame:
    return gpd.read_file(MUNDO)


def panel_mundo(ax, w) -> None:
    w.plot(ax=ax, color=LAND, ec=GREY, lw=0.3)
    if GLOBAL.exists():
        g = pd.read_csv(GLOBAL)
        # Admite tanto las coordenadas por parcela como un conteo por celda.
        if {"lon_bin", "lat_bin", "n"} <= set(g.columns):
            ax.scatter(g.lon_bin, g.lat_bin, s=3 + 9 * (g.n / g.n.max()) ** 0.5,
                       color=COL["Global"], alpha=0.65, lw=0, zorder=3)
            etiqueta = f"sPlotOpen, {int(g.n.sum()):,} plots"
        else:
            ax.scatter(g.lon, g.lat, s=2.5, color=COL["Global"], alpha=0.5, lw=0, zorder=3)
            etiqueta = f"sPlotOpen, {len(g):,} plots"
    else:
        etiqueta = "sPlotOpen coordinates pending"
    ax.add_patch(Rectangle((CHILE[0], CHILE[2]), CHILE[1] - CHILE[0], CHILE[3] - CHILE[2],
                           fc="none", ec=DARK, lw=1.3, zorder=5))
    ax.set_xlim(-180, 180); ax.set_ylim(-60, 85)
    ax.set_facecolor(SEA); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GREY)
    ax.set_title("a  Global extent", loc="left", fontweight="bold")
    ax.annotate(etiqueta, xy=(0.012, 0.03), xycoords="axes fraction", fontsize=8.5,
                color=COL["Global"], fontweight="bold")


def panel_chile(ax, w) -> None:
    w.plot(ax=ax, color=LAND, ec=GREY, lw=0.4)
    p = pd.read_parquet(ROOT / "data" / "derived" / "plots_unified.parquet")
    for nombre, (lo, hi) in VENTANAS.items():
        ax.add_patch(Rectangle((CHILE[0], lo), CHILE[1] - CHILE[0], hi - lo,
                               fc=COL[nombre], alpha=0.16, ec=COL[nombre], lw=1.3, zorder=2))
        ax.annotate(nombre, xy=(CHILE[1] - 0.4, hi - 0.5), ha="right", va="top", fontsize=8.5,
                    color=COL[nombre], fontweight="bold", zorder=6)
    ax.scatter(p.lon, p.lat, s=2.2, color=DARK, alpha=0.55, lw=0, zorder=4)
    ax.set_xlim(CHILE[0], CHILE[1]); ax.set_ylim(CHILE[2], CHILE[3])
    ax.set_facecolor(SEA); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(DARK)
    ax.set_title("b  Three nested windows", loc="left", fontweight="bold")
    ax.annotate(f"{len(p):,} plots", xy=(0.04, 0.02), xycoords="axes fraction", fontsize=8.5,
                color=DARK, fontweight="bold")


def main() -> None:
    w = mundo()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(12.6, 5.2),
                                   gridspec_kw=dict(width_ratios=[2.5, 1], wspace=0.06))
    panel_mundo(axa, w)
    panel_chile(axb, w)
    for y in (CHILE[2], CHILE[3]):
        fig.add_artist(ConnectionPatch(xyA=(CHILE[1], y), xyB=(CHILE[0], y), coordsA="data",
                                       coordsB="data", axesA=axa, axesB=axb, color=DARK,
                                       lw=0.8, ls=(0, (3, 2))))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig00b_mapa.{ext}", dpi=DPI, bbox_inches="tight")
    print(f"-> {FIG}/fig00b_mapa.pdf"
          + ("" if GLOBAL.exists() else f"   (falta {GLOBAL.name}: panel a sin parcelas)"))


if __name__ == "__main__":
    main()
