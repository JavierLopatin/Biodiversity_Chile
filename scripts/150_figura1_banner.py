#!/usr/bin/env python3
"""Figura 1, variante en banda: mundo arriba, los tres zooms en fila, el analisis abajo.

Tercera puesta en pagina de la misma idea. La `149` encadena cuatro mapas en rejilla 2x2 y deja
mucho aire, porque cada uno conserva su aspecto geografico dentro de una celda fija y Chile es
largo y angosto. Aqui el ancho de cada panel es PROPORCIONAL A SU ASPECTO, asi que los tres
zooms llenan la fila sin huecos y sin deformar la geografia, y la lectura es de arriba abajo:
donde estamos, cuanto nos acercamos, que hacemos adentro.

El mundo va de banda completa porque su aspecto (360 por 142 grados) no cabe en la misma fila
que un pais de 12 por 28 sin reducir uno de los dos a un hilo.

Uso:
    python scripts/150_figura1_banner.py
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
MUNDO = ROOT / "data" / "external" / "naturalearth_lowres" / "naturalearth_lowres.shp"
GLOBAL = ROOT / "results" / "tables" / "splotopen_coordenadas.csv"
FIG = ROOT / "results" / "figures"

DPI = 300
INK, SLATE, HAIR, LAND = "#2B2B2B", "#3B4A5A", "#B9C2CB", "#E8E8E6"
GLOBO = (-180, 180, -58, 84)
ZOOMS = [("National", (-77.5, -65.5, -57.0, -29.0), "#2B5D8C", "3,102 plots · 24.3°", 2.6),
         ("Regional", (-75.5, -70.0, -44.5, -35.5), "#4C9F70", "1,246 plots · 8.0°", 5.0),
         ("Local",    (-74.2, -70.8, -41.4, -38.6), "#D4842A", "488 plots · 2.0°", 9.0)]
plt.rcParams.update({"font.size": 8.4})


def desnudo(ax, color, lw=1.6) -> None:
    ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("white")
    for sp in ax.spines.values():
        sp.set_color(color); sp.set_linewidth(lw)


def main() -> None:
    w = gpd.read_file(MUNDO)
    p = pd.read_parquet(ROOT / "data" / "derived" / "plots_unified.parquet")
    anchos = [(e[1] - e[0]) / (e[3] - e[2]) for _, e, _, _, _ in ZOOMS]

    fig = plt.figure(figsize=(11.8, 9.4))
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1.0, 2.25, 1.15], hspace=0.17)
    ax0 = fig.add_subplot(gs[0])
    gsz = gs[1].subgridspec(1, 3, width_ratios=anchos, wspace=0.07)
    ejes = [fig.add_subplot(gsz[i]) for i in range(3)]
    axe = fig.add_subplot(gs[2])

    # --- banner mundial ---
    w.plot(ax=ax0, color=LAND, ec="white", lw=0.3, zorder=1)
    if GLOBAL.exists():
        g = pd.read_csv(GLOBAL)
        ax0.scatter(g.lon_bin, g.lat_bin, s=1.5 + 7 * (g.n / g.n.max()) ** 0.5,
                    color="#6B4E9B", alpha=0.7, lw=0, zorder=3)
    e = ZOOMS[0][1]
    ax0.add_patch(Rectangle((e[0], e[2]), e[1] - e[0], e[3] - e[2], fc="none", ec=INK, lw=1.2,
                            zorder=6))
    ax0.set_xlim(*GLOBO[:2]); ax0.set_ylim(*GLOBO[2:]); ax0.set_aspect("equal")
    desnudo(ax0, "#6B4E9B")
    ax0.set_title("a  Global", loc="left", fontweight="bold", fontsize=9.8, color="#6B4E9B",
                  pad=4)
    ax0.annotate("13,389 plots · 180° of latitude", xy=(0.5, -0.06), xycoords="axes fraction",
                 ha="center", va="top", fontsize=7.8, color=INK)

    # --- los tres zooms ---
    for i, ((nombre, ext, color, sub, tam), ax) in enumerate(zip(ZOOMS, ejes)):
        w.plot(ax=ax, color=LAND, ec="white", lw=0.3, zorder=1)
        m = (p.lon >= ext[0]) & (p.lon <= ext[1]) & (p.lat >= ext[2]) & (p.lat <= ext[3])
        ax.scatter(p.lon[m], p.lat[m], s=tam, color=color, alpha=0.6, lw=0, zorder=3)
        if i + 1 < len(ZOOMS):
            s = ZOOMS[i + 1][1]
            ax.add_patch(Rectangle((s[0], s[2]), s[1] - s[0], s[3] - s[2], fc="none", ec=INK,
                                   lw=1.2, zorder=6))
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
        desnudo(ax, color)
        ax.set_title(f"{'bcd'[i]}  {nombre}", loc="left", fontweight="bold", fontsize=9.8,
                     color=color, pad=4)
        ax.annotate(sub, xy=(0.5, -0.035), xycoords="axes fraction", ha="center", va="top",
                    fontsize=7.8, color=INK)
    for i in range(2):
        s = ZOOMS[i + 1][1]
        fig.add_artist(ConnectionPatch(xyA=(s[1], s[3]), xyB=(s[0], s[3]), coordsA="data",
                                       coordsB="data", axesA=ejes[i], axesB=ejes[i + 1],
                                       color=HAIR, lw=1.0, ls=(0, (3, 2))))
    fig.add_artist(ConnectionPatch(xyA=(e[1], e[2]), xyB=(e[0], e[3]), coordsA="data",
                                   coordsB="data", axesA=ax0, axesB=ejes[0], color=HAIR,
                                   lw=1.0, ls=(0, (3, 2))))

    # --- franja del analisis, en flujo horizontal ---
    axe.set_xlim(0, 1); axe.set_ylim(0, 1); axe.axis("off")
    axe.set_title("e  The same comparison inside each extent", loc="left", fontweight="bold",
                  fontsize=9.8, color=INK, pad=4)

    def caja(x, y, w_, h_, color, titulo, sub):
        axe.add_patch(FancyBboxPatch((x, y), w_, h_,
                                     boxstyle="round,pad=0.006,rounding_size=0.05",
                                     fc="white", ec=color, lw=1.3, zorder=3))
        axe.text(x + w_ / 2, y + h_ * 0.68, titulo, ha="center", fontsize=9,
                 fontweight="bold", color=color)
        axe.text(x + w_ / 2, y + h_ * 0.30, sub, ha="center", va="center", fontsize=7.4,
                 color=INK, linespacing=1.35)

    caja(0.015, 0.56, 0.235, 0.38, "#4C78A8", "Design", "reflectance + climate\n+ topography")
    caja(0.015, 0.06, 0.235, 0.38, INK, "Location", "lon, lat, elevation")
    caja(0.295, 0.06, 0.235, 0.38, "#D4842A", "Climate", "climate + topography")
    axe.text(0.1325, 0.50, "measured against", ha="center", fontsize=7.3, color=SLATE,
             style="italic")
    caja(0.60, 0.30, 0.25, 0.42, "#C0392B", "Margin",
         "difference in out-of-fold $R^2$,\nblock cross-validation,\nblock bootstrap")
    for p0 in ((0.25, 0.75), (0.25, 0.25), (0.53, 0.25)):
        axe.add_patch(FancyArrowPatch(p0, (0.60, 0.51), arrowstyle="-|>", mutation_scale=10,
                                      lw=1.2, color=SLATE, zorder=4, shrinkA=3, shrinkB=3))
    axe.text(0.925, 0.51, "reported at\nall four\nextents", ha="center", va="center",
             fontsize=7.6, color=SLATE, style="italic", linespacing=1.4)
    axe.add_patch(FancyArrowPatch((0.855, 0.51), (0.885, 0.51), arrowstyle="-|>",
                                  mutation_scale=10, lw=1.2, color=SLATE, zorder=4))

    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig00e_banner.{ext}", dpi=DPI, bbox_inches="tight")
    print(f"-> {FIG}/fig00e_banner.pdf")


if __name__ == "__main__":
    main()
