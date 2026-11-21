#!/usr/bin/env python3
"""Figura 1, variante en cascada: el mismo analisis bajando cuatro ordenes de magnitud.

La version `147` pone el mundo y Chile uno al lado del otro y resume las ventanas en bandas de
color. Esta las dibuja: cuatro mapas encadenados, cada uno con el recuadro de lo que viene
despues, de 180 grados de latitud a 2. Lo que se gana es que la escalera deja de ser una
convencion grafica y pasa a ser visible --el lector ve cuanta tierra desaparece en cada paso--,
y que cada ventana muestra sus propias parcelas en vez de una banda. Lo que se pierde es la
comparacion directa mundo-Chile en un solo golpe de vista.

Cada mapa conserva su aspecto geografico real; por eso van en rejilla 2x2 y no en fila, donde
un Chile de 12 por 26 grados al lado de un mundo de 360 por 142 quedaria como un hilo.

Uso:
    python scripts/149_figura1_cascada.py
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
MUNDO = ROOT / "data" / "external" / "naturalearth_lowres" / "naturalearth_lowres.shp"
GLOBAL = ROOT / "results" / "tables" / "splotopen_coordenadas.csv"
FIG = ROOT / "results" / "figures"

DPI = 300
INK, SLATE, HAIR, LAND = "#2B2B2B", "#3B4A5A", "#B9C2CB", "#E8E8E6"
#: nombre -> (lon0, lon1, lat0, lat1, color, subtitulo)
VISTAS = [
    ("Global",   (-180, 180, -58, 84),      "#6B4E9B", "13,389 plots · 180° of latitude"),
    ("National", (-77.5, -65.5, -57, -29),  "#2B5D8C", "3,102 plots · 24.3°"),
    ("Regional", (-75.5, -70.0, -44.5, -35.5), "#4C9F70", "1,246 plots · 8.0°"),
    ("Local",    (-74.2, -70.8, -41.4, -38.6), "#D4842A", "488 plots · 2.0°"),
]
plt.rcParams.update({"font.size": 8.4})


def mapa(ax, w, nombre, ext, color, sub, p, siguiente, letra) -> None:
    w.plot(ax=ax, color=LAND, ec="white", lw=0.3, zorder=1)
    if nombre == "Global":
        if GLOBAL.exists():
            g = pd.read_csv(GLOBAL)
            ax.scatter(g.lon_bin, g.lat_bin, s=1.5 + 7 * (g.n / g.n.max()) ** 0.5,
                       color=color, alpha=0.7, lw=0, zorder=3)
    else:
        m = ((p.lon >= ext[0]) & (p.lon <= ext[1]) & (p.lat >= ext[2]) & (p.lat <= ext[3]))
        ax.scatter(p.lon[m], p.lat[m], s=2.6 if nombre == "National" else 5.5, color=color,
                   alpha=0.6, lw=0, zorder=3)
    if siguiente is not None:
        e = siguiente
        ax.add_patch(Rectangle((e[0], e[2]), e[1] - e[0], e[3] - e[2], fc="none", ec=INK,
                               lw=1.2, zorder=6))
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("white")
    for sp in ax.spines.values():
        sp.set_color(color); sp.set_linewidth(1.6)
    ax.set_title(f"{letra}  {nombre}", loc="left", fontweight="bold", fontsize=9.8, color=color,
                 pad=4)
    ax.annotate(sub, xy=(0.5, -0.045), xycoords="axes fraction", ha="center", va="top",
                fontsize=7.8, color=INK)


def panel_analisis(ax) -> None:
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("e  The same comparison inside each extent", loc="left", fontweight="bold",
                 fontsize=9.8, color=INK, pad=4)

    def caja(x, y, w, h, color, titulo, sub):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.008,rounding_size=0.03",
                                    fc="white", ec=color, lw=1.3, zorder=3))
        ax.text(x + w / 2, y + h * 0.66, titulo, ha="center", fontsize=8.8,
                fontweight="bold", color=color)
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=7.4,
                color=INK, linespacing=1.4)

    caja(0.03, 0.70, 0.40, 0.21, "#4C78A8", "Design",
         "reflectance + climate\n+ topography")
    caja(0.03, 0.38, 0.40, 0.18, INK, "Location", "lon, lat, elevation")
    caja(0.03, 0.09, 0.40, 0.18, "#D4842A", "Climate", "climate + topography")
    ax.text(0.23, 0.625, "measured against", ha="center", fontsize=7.2, color=SLATE,
            style="italic")
    caja(0.57, 0.38, 0.38, 0.26, "#C0392B", "Margin",
         "difference in\nout-of-fold $R^2$,\nblock cross-validation")
    for y in (0.805, 0.47, 0.18):
        ax.add_patch(FancyArrowPatch((0.43, y), (0.57, 0.51), arrowstyle="-|>",
                                     mutation_scale=10, lw=1.2, color=SLATE, zorder=4,
                                     shrinkA=2, shrinkB=2))
    ax.text(0.76, 0.28, "reported at all\nfour extents", ha="center", va="top", fontsize=7.6,
            color=SLATE, style="italic", linespacing=1.4)


def main() -> None:
    w = gpd.read_file(MUNDO)
    p = pd.read_parquet(ROOT / "data" / "derived" / "plots_unified.parquet")
    fig = plt.figure(figsize=(12.0, 7.6))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.35, 1, 1.25], height_ratios=[1, 1],
                  wspace=0.14, hspace=0.26)
    ejes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
            fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    for i, ((nombre, ext, color, sub), ax) in enumerate(zip(VISTAS, ejes)):
        sig = VISTAS[i + 1][1] if i + 1 < len(VISTAS) else None
        mapa(ax, w, nombre, ext, color, sub, p, sig, "abcd"[i])
    # conectores del encadenamiento, en el orden del zoom
    for i in range(3):
        a, b = ejes[i], ejes[i + 1]
        e = VISTAS[i + 1][1]
        con = ConnectionPatch(xyA=(e[1], e[3]), xyB=(e[0], e[3]), coordsA="data",
                              coordsB="data", axesA=a, axesB=b, color=HAIR, lw=1.0,
                              ls=(0, (3, 2)), zorder=0)
        fig.add_artist(con)
    panel_analisis(fig.add_subplot(gs[:, 2]))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig00d_cascada.{ext}", dpi=DPI, bbox_inches="tight")
    print(f"-> {FIG}/fig00d_cascada.pdf")


if __name__ == "__main__":
    main()
