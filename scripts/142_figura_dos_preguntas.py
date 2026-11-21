#!/usr/bin/env python3
"""Las dos preguntas, una al lado de la otra: que agrega la reflectancia sobre la UBICACION y
que agrega sobre el CLIMA.

Separadas no se ven; juntas se ve que la respuesta se invierte. La riqueza gana a la izquierda
y no gana nada a la derecha --el clima ya sabia cuantas especies hay--; la composicion hace lo
contrario. Esa inversion es el resultado del paper y no hay forma de mostrarla con un panel.

Las dos columnas comparten filas y orden, agrupadas por familia de respuesta, para que la
comparacion sea horizontal y no entre figuras.

Uso:
    python scripts/142_figura_dos_preguntas.py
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

from biodiv import figures as fg              # noqa: E402
from biodiv import facetas_paper as FP          # noqa: E402

# Los dos paneles son la misma extension (nacional), asi que comparten su color: lo que
# cambia entre ellos es la linea base, y eso lo dicen la letra del panel y el eje x.
BLUE = ORANGE = fg.EXTENT["national"]["color"]
GREY, DARK = fg.NEUTRAL["grid"], fg.NEUTRAL["zero"]
DPI = 300
# El estilo y la codificacion visual vienen del registro de `biodiv.figures`, no de
# constantes locales: cada script tenia sus propios hex y su propio cuerpo de letra, y
# derivaban. Nature Communications pide Arial/Helvetica y 5--8 pt al tamano de impresion.
fg.set_paper_style()
PANELES = [("significancia_margen.csv", BLUE,
            "a", "margin over the location baseline"),
           ("significancia_incremento_clima.csv", ORANGE,
            "b", "gain over the climate baseline")]

def datos(archivo: str) -> pd.DataFrame:
    d = pd.read_csv(TAB / archivo)
    d = d[(d.modelo == "gm_clima") & d.faceta.isin(FP.ORDEN)]
    return d.set_index("faceta")

def main() -> None:
    orden, etiquetas = [], []
    for fam, fs in FP.FAMILIAS:
        fs = [f for f in fs if f in FP.ORDEN]
        if fs:
            orden.append((fam, fs))
    filas = [f for _, fs in orden for f in fs][::-1]
    y = {f: i for i, f in enumerate(filas)}

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 0.33 * len(filas) + 1.9), sharey=True,
                             gridspec_kw=dict(wspace=0.06))
    for ax, (archivo, color, titulo, xlab) in zip(axes, PANELES):
        d = datos(archivo)
        for f in filas:
            if f not in d.index:
                continue
            r = d.loc[f]
            sig = (r.q_margen < 0.05) and (r.margen > 0)
            c = color if sig else GREY
            ax.plot([r.margen_lo, r.margen_hi], [y[f]] * 2, "-", color=c, lw=1.4, alpha=0.55)
            ax.plot(r.margen, y[f], "o", color=c, ms=6, mec="white", mew=0.7, zorder=3)
            if sig:
                ax.annotate("*", xy=(r.margen_hi, y[f]), xytext=(4, -3.5),
                            textcoords="offset points", fontsize=12, color=c)
        ax.axvline(0, color=DARK, lw=1.1, ls="--")
        ax.set_title(titulo, loc="left", fontweight="bold")
        ax.set_xlabel(xlab)
        ax.grid(axis="y", color=GREY, alpha=0.16, lw=0.6)
        ax.set_ylim(-0.9, len(filas) - 0.1)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_yticks(range(len(filas)))
    axes[0].set_yticklabels([FP.LAB.get(f, f) for f in filas])
    # Las familias van a la DERECHA del panel b y en horizontal. A la izquierda y rotadas se
    # pisaban: con una familia de una sola fila (diversidad oscura) no hay alto donde poner
    # texto vertical sin invadir a las vecinas.
    CORTO = {"Taxonomic richness": "Richness", "Phylogenetic": "Phylogenetic",
             "Compositional uniqueness": "Uniqueness (LCBD)", "Dark diversity": "Dark",
             "Floristic composition (ordination)": "Composition (ordination)"}
    for fam, fs in orden:
        ys = [y[f] for f in fs if f in y]
        if not ys:
            continue
        axes[1].plot([1.015, 1.015], [min(ys) - 0.4, max(ys) + 0.4], "-", color=GREY, lw=1.3,
                     transform=axes[1].get_yaxis_transform(), clip_on=False)
        axes[1].annotate(CORTO.get(fam, fam), xy=(1.03, (min(ys) + max(ys)) / 2),
                         xycoords=("axes fraction", "data"), ha="left", va="center",
                         fontsize=9, color=DARK, annotation_clip=False)

    fig.legend(handles=[Line2D([], [], marker="o", color=BLUE, ls="none", ms=6,
                               label="gain over location"),
                        Line2D([], [], marker="o", color=ORANGE, ls="none", ms=6,
                               label="gain over climate"),
                        Line2D([], [], marker="o", color=GREY, ls="none", ms=6,
                               label="not significant")],
               loc="lower center", bbox_to_anchor=(0.5, -0.055), ncol=3, frameon=False,
               fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig08_dos_preguntas.{ext}", dpi=DPI, bbox_inches="tight")
    print(f"-> {FIG}/fig08_dos_preguntas.pdf")

if __name__ == "__main__":
    main()
