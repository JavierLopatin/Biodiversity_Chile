#!/usr/bin/env python3
"""Suplemento: la figura 3 repetida en cada extension, variable por variable.

La figura 3 del texto principal responde "que agrega la reflectancia sobre la ubicacion" a UNA
extension y con el R2 centrado dentro de bandas de 2 grados. Esta la repite en las tres
ventanas anidadas con la misma gramatica visual --marca vertical la linea base, circulo la
reflectancia sola, triangulo la reflectancia con clima-- para que se pueda ver por variable,
y no solo en promedio, que le hace al margen acortar el gradiente.

DOS AVISOS QUE EL PIE DE FIGURA TIENE QUE REPETIR, porque sin ellos la figura se lee mal:

1. ESTOS R2 SON AGRUPADOS, no centrados dentro de banda. En la ventana local hay una sola
   banda de 2 grados, asi que centrar seria degenerado; el precio es que estos numeros NO son
   los de la figura 3 y no se pueden poner al lado. La diferencia no es cosmetica: a extension
   nacional la riqueza cruda da +0,154 centrada dentro de banda y NEGATIVO agrupada, porque
   agrupado el gradiente latitudinal esta dentro del R2 y la ubicacion lo predice casi entero.
   Esa brecha es el argumento de R1, no un error.

2. SON SOLO LIVING TREES (2.020 parcelas), no el pool unificado: las tres ventanas tienen que
   salir del mismo inventario para que la comparacion entre ellas sea limpia.

Uso:
    python scripts/150_figura_escalas_por_variable.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
from biodiv import facetas_paper as FP          # noqa: E402

BLUE, ORANGE, GREY, DARK = "#4C78A8", "#E8832A", "#9A9A9A", "#333333"
DPI = 300
VENT = [("nacional", "a  National, 24.3°"), ("regional", "b  Regional, 8.0°"),
        ("local", "c  Local, 2.0°")]
plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 9})


def carga() -> pd.DataFrame:
    """Los dos disenos en una tabla, con la linea base y el diseno en R2 absoluto.

    El `R2_nulo` tiene que ser el mismo en las dos corridas: es la misma linea base sobre las
    mismas parcelas. Si difiere, una de las dos se corrio con otra semilla y las mancuernas no
    comparten origen -- que es justo lo que la figura dibuja.
    """
    k = ["faceta", "ventana", "draw"]
    c = pd.read_csv(TAB / "escalas_anidadas.csv")
    r = pd.read_csv(TAB / "escalas_anidadas_reflectancia.csv")
    com = sorted(set(c.faceta) & set(r.faceta))
    c, r = c[c.faceta.isin(com)], r[r.faceta.isin(com)]
    m = c.merge(r[k + ["R2_diseno", "R2_nulo", "margen"]], on=k, suffixes=("", "_refl"))
    dif = (m.R2_nulo - m.R2_nulo_refl).abs().max()
    assert dif < 1e-9, f"la linea base difiere entre corridas (max {dif})"
    g = (m[m.faceta.isin(FP.ORDEN)]
         .groupby(["faceta", "ventana"])[["R2_nulo", "R2_diseno", "R2_diseno_refl",
                                          "margen", "margen_refl"]].mean())
    return g


def panel(ax, g: pd.DataFrame, vent: str, titulo: str, facetas: list[str], primero: bool):
    y = {f: i for i, f in enumerate(facetas)}
    for fac in facetas:
        if (fac, vent) not in g.index:
            continue
        r = g.loc[(fac, vent)]
        i = y[fac]
        ax.plot([r.R2_nulo] * 2, [i - 0.34, i + 0.34], color=DARK, lw=1.6, zorder=3,
                solid_capstyle="butt")
        for col, mar, mk, c_win, dy in (("R2_diseno_refl", "margen_refl", "o", BLUE, -0.17),
                                        ("R2_diseno", "margen", "^", ORANGE, +0.17)):
            gana = bool(r[mar] > 0)
            c = c_win if gana else GREY
            ax.plot([r.R2_nulo, r[col]], [i + dy] * 2, color=c, lw=2.3 if gana else 1.3,
                    alpha=1.0 if gana else 0.55, zorder=2, solid_capstyle="round")
            ax.plot(r[col], i + dy, mk, ms=6 if gana else 4.8, color=c, mec="white",
                    mew=0.7, zorder=4)
    ax.axvline(0, color=DARK, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(len(facetas)))
    ax.set_yticklabels([FP.LAB.get(f, f) for f in facetas] if primero else [])
    ax.set_title(titulo, loc="left", fontweight="bold")
    ax.grid(axis="x", lw=0.4, color="#DDDDDD", zorder=0)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.set_ylim(len(facetas) - 0.4, -0.8)


def main() -> None:
    g = carga()
    facetas = [f for f in FP.ORDEN if f in {i for i, _ in g.index}]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 0.42 * len(facetas) + 2.0), sharex=True,
                             gridspec_kw=dict(wspace=0.05))
    for ax, (vent, tit) in zip(axes, VENT):
        panel(ax, g, vent, tit, facetas, ax is axes[0])
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlabel("pooled out-of-fold $R^2$ (Living Trees only)")

    fig.legend(handles=[
        Line2D([], [], ls="-", lw=1.6, color=DARK, label="location baseline (lon, lat, elev.)"),
        Line2D([], [], marker="o", ls="-", ms=6, lw=2.2, color=BLUE,
               label="reflectance alone — gain"),
        Line2D([], [], marker="^", ls="-", ms=6, lw=2.2, color=ORANGE,
               label="reflectance + climate — gain"),
        Line2D([], [], marker="s", ls="-", ms=5, lw=1.3, color=GREY, alpha=0.55,
               label="loss over the baseline")],
        loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False, fontsize=8.5)

    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"figS10_escalas_por_variable.{ext}", dpi=DPI, bbox_inches="tight")
    print(f"-> {FIG}/figS10_escalas_por_variable.pdf  ({len(facetas)} variables)")
    print(g.groupby("ventana")[["margen_refl", "margen"]].mean().round(3)
          .reindex(["nacional", "regional", "local"]).to_string())


if __name__ == "__main__":
    main()
