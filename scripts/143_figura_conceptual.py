#!/usr/bin/env python3
"""Figura conceptual: las cuatro extensiones anidadas y que se hace dentro de cada una.

El paper mide lo mismo a cuatro extensiones --global, nacional, regional, local-- que abarcan
dos ordenes de magnitud de gradiente latitudinal, de 180 a 2 grados. La figura existe porque
esa escalera es el diseno, y en el texto se reparte entre cuatro secciones: sin un lugar donde
verla entera, el lector no sabe que las cuatro responden la misma pregunta.

Panel a: la escalera. Columna izquierda en latitud completa para situar el global; columna
derecha ampliada sobre Chile, con conectores, porque 24 grados dentro de 180 son invisibles.
Panel b: el analisis, igual en las cuatro --un diseno, dos lineas base, un margen, tres
controles.

Sin texto explicativo: lo que la figura necesita decir va en la leyenda del .tex.

Uso:
    python scripts/143_figura_conceptual.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

DPI = 300
DARK, GREY, LIGHT = "#333333", "#9A9A9A", "#DDDDDD"
#: nombre -> (lat_sur, lat_norte, color, n parcelas, extension en grados, red)
ESCALAS = {
    "Global":   (-90.0, 90.0, "#6B4E9B", "13,389 plots", "180°", "sPlotOpen"),
    "National": (-55.0, -30.6, "#2B5D8C", "3,102 plots", "24.3°", "Parcelas-CL + Living Trees"),
    "Regional": (-44.0, -36.0, "#4C9F70", "1,246 plots", "8.0°", "Living Trees"),
    "Local":    (-41.0, -39.0, "#D4842A", "488 plots", "2.0°", "Living Trees"),
}
plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "axes.titlesize": 11})


def caja(ax, x, y, w, h, texto, color, fs=8.5, negrita=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc="white", ec=color, lw=1.4, zorder=3))
    ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", fontsize=fs, color=DARK,
            zorder=4, fontweight="bold" if negrita else "normal", linespacing=1.45)


def flecha(ax, p0, p1, color=GREY):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11, lw=1.2,
                                 color=color, zorder=2, shrinkA=2, shrinkB=2))


def panel_escalera(ax) -> None:
    ax.set_xlim(0, 1); ax.set_ylim(-95, 95); ax.axis("off")
    xg, wg, xz, wz = 0.06, 0.13, 0.46, 0.13           # columna global y columna ampliada
    lo_z, hi_z = -58.0, -27.0                          # rango de la ampliacion

    def a_zoom(lat: float) -> float:
        return -95 + (lat - lo_z) / (hi_z - lo_z) * 190

    ax.add_patch(Rectangle((xg, -90), wg, 180, fc=LIGHT, ec=GREY, lw=1.0, zorder=1))
    for lat in (-90, -45, 0, 45, 90):
        ax.plot([xg, xg + wg], [lat, lat], "-", color="white", lw=0.8, zorder=2)
        ax.text(xg - 0.012, lat, f"{abs(lat)}°{'S' if lat < 0 else ('N' if lat else '')}",
                ha="right", va="center", fontsize=7.5, color=GREY)
    c = ESCALAS["Global"][2]
    ax.add_patch(Rectangle((xg, -90), wg, 180, fc=c, alpha=0.30, ec=c, lw=1.6, zorder=3))
    ax.text(xg + wg / 2, 70, "Global", ha="center", va="center", fontsize=9.5,
            fontweight="bold", color="white", zorder=4)

    # el recuadro de Chile y los conectores a la columna ampliada
    ax.add_patch(Rectangle((xg, lo_z), wg, hi_z - lo_z, fc="none", ec=DARK, lw=1.2,
                           ls=(0, (3, 2)), zorder=5))
    for lat_src, y_dst in ((hi_z, 95), (lo_z, -95)):
        ax.plot([xg + wg, xz], [lat_src, y_dst], color=DARK, lw=0.8, ls=(0, (3, 2)),
                zorder=2, clip_on=False)

    ax.add_patch(Rectangle((xz, -95), wz, 190, fc=LIGHT, ec=GREY, lw=1.0, zorder=1))
    for lat in (-30, -40, -50):
        ax.plot([xz, xz + wz], [a_zoom(lat)] * 2, "-", color="white", lw=0.8, zorder=2)
        ax.text(xz - 0.012, a_zoom(lat), f"{abs(lat)}°S", ha="right", va="center",
                fontsize=7.5, color=GREY)
    # Las etiquetas van en ranuras fijas y bien separadas, con linea guia hasta su banda: los
    # centros de la regional y la local caen casi en la misma latitud (-40) y rotuladas al
    # centro se superponen.
    RANURA = {"National": 64.0, "Regional": 0.0, "Local": -64.0}
    for i, nombre in enumerate(("National", "Regional", "Local")):
        lo_b, hi_b, c, npl, ext, red = ESCALAS[nombre]
        x = xz + i * 0.013
        w = wz - i * 0.026
        ax.add_patch(Rectangle((x, a_zoom(lo_b)), w, a_zoom(hi_b) - a_zoom(lo_b), fc=c,
                               alpha=0.32, ec=c, lw=1.6, zorder=3 + i))
        yc, yl = (a_zoom(lo_b) + a_zoom(hi_b)) / 2, RANURA[nombre]
        ax.plot([x + w, xz + wz + 0.03], [yc, yl], color=c, lw=1.0, alpha=0.85, zorder=2)
        ax.plot([x + w], [yc], "o", color=c, ms=3.5, zorder=6)
        ax.annotate(f"{nombre}  ·  {ext}\n{npl}\n{red}", xy=(xz + wz + 0.04, yl),
                    ha="left", va="center", fontsize=8.5, color=DARK, linespacing=1.6,
                    zorder=6)
    gl = ESCALAS["Global"]
    ax.annotate(f"Global  ·  {gl[4]}\n{gl[3]}\n{gl[5]}", xy=(xg + wg / 2, -103),
                ha="center", va="top", fontsize=8.5, color=DARK, linespacing=1.6,
                annotation_clip=False)
    ax.set_title("a  Four nested extents", loc="left", fontweight="bold", pad=10)


def panel_analisis(ax) -> None:
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("b  The same comparison inside each extent", loc="left", fontweight="bold",
                 pad=10)
    caja(ax, 0.02, 0.74, 0.26, 0.15,
         "Reflectance\n+ climate + topography", "#4C78A8", negrita=True)
    caja(ax, 0.02, 0.44, 0.26, 0.11, "Location\nlon, lat, elevation", "#333333")
    caja(ax, 0.02, 0.26, 0.26, 0.11, "Climate\nclimate + topography", "#E8832A")
    ax.text(0.15, 0.60, "measured against", ha="center", va="center", fontsize=8,
            color=GREY, style="italic")
    caja(ax, 0.40, 0.44, 0.24, 0.21,
         "Margin\nout-of-fold $R^2$,\ncentred within bands", "#C0392B", negrita=True)
    for y in (0.815, 0.495, 0.315):
        flecha(ax, (0.28, y), (0.40, 0.55))
    ax.text(0.76, 0.80, "Controls", ha="center", fontsize=9, fontweight="bold", color=DARK)
    for i, t in enumerate(("Neighbourhood\nbuffered leave-one-out",
                           "Extent\nthe four scales in a",
                           "Analysis\n3 representations, 4 architectures")):
        caja(ax, 0.68, 0.56 - i * 0.185, 0.30, 0.135, t, GREY, fs=8)
        flecha(ax, (0.64, 0.545), (0.68, 0.625 - i * 0.185))


def main() -> None:
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(13.2, 5.6),
                                   gridspec_kw=dict(width_ratios=[1.12, 1], wspace=0.04))
    panel_escalera(axa)
    panel_analisis(axb)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig00_conceptual.{ext}", dpi=DPI, bbox_inches="tight")
    print(f"-> {FIG}/fig00_conceptual.pdf")


if __name__ == "__main__":
    main()
