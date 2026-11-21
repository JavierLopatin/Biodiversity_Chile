#!/usr/bin/env python3
"""El salto por protocolo de validacion, medido en las cuatro extensiones.

Reemplaza al panel b de la figura del optimismo, que media el mismo salto en UNA sola
extension y sobre cinco variables de la fase de tamizaje --nombres que ya no existen en el
paper (`lcbd_cover`, `hill_q1`)-- y que ademas tenia la misma forma visual que el panel a de
la figura de lineas base, invitando a comparar dos cosas que no son comparables.

QUE MIDE
--------
El `R2` de la LINEA BASE DE UBICACION (longitud, latitud, elevacion) bajo dos protocolos:

    aleatorio   los folds asignan PARCELAS sueltas, que es el protocolo por defecto del campo
    bloques     los folds asignan BLOQUES de 20 km enteros, que es el del paper

La distancia vertical entre las dos series ES el optimismo del protocolo. Todo lo demas
--parcelas, semilla, modelo, sorteos-- es identico entre las dos corridas de cada extension,
asi que la diferencia no admite otra explicacion.

POR QUE LA LINEA BASE Y NO EL DISENO
------------------------------------
Porque es el caso extremo y el que decide el argumento: un modelo de tres coordenadas no puede
tener capacidad predictiva fuera de su vecindad, asi que todo lo que gana al pasar a folds
aleatorios es fuga de posicion y nada mas. Si el optimismo se midiera sobre el diseno completo
siempre quedaria la duda de cuanto es fuga y cuanto es senal.

LAS CUATRO EXTENSIONES NO SON CUATRO PUNTOS DE UNA MISMA CURVA
--------------------------------------------------------------
Las tres ventanas chilenas son subconjuntos ANIDADOS del mismo inventario, submuestreados a n
comun (400 parcelas, 10 sorteos) para que solo cambie la extension y no el tamano de muestra.
El global es OTRO inventario, sPlotOpen, con sus propias nueve variables y su propio protocolo.
Por eso va separado por una linea y nunca unido por el mismo trazo a los otros tres.

La ventana censal, el tercer esquema del panel viejo, existe solo a extension nacional:
sPlotOpen no tiene analogo. Se reporta en el texto, no aqui.

Uso:
    python scripts/152_figura_optimismo_escalas.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biodiv import figures as fg                 # noqa: E402
from biodiv import facetas_paper as FP           # noqa: E402

fg.set_paper_style()

TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
#: Dos pares de tablas, y la eleccion NO es cosmetica.
#:
#:   `escalas_anidadas*`  n comun de 400 parcelas por ventana. Correcto para medir MARGENES,
#:                        porque aisla la extension del tamano de muestra. INSERVIBLE para
#:                        medir el optimismo del protocolo: con 400 parcelas en ~250 bloques
#:                        de 20 km quedan 1,6 parcelas por bloque, asi que asignar bloques
#:                        enteros a folds es casi asignar parcelas y el salto medido se
#:                        desploma a +0,01 cuando sobre el pool completo es +0,17.
#:   `escalas_completo*`  todas las parcelas de cada ventana. El `n` VARIA entre ventanas y
#:                        hay que declararlo en la leyenda, pero el protocolo de bloques hace
#:                        su trabajo y el salto es el que el paper reporta.
PARES = {
    "completo": (TAB / "escalas_completo_bloques.csv", TAB / "escalas_completo_aleatorio.csv"),
    "submuestreado": (TAB / "escalas_anidadas.csv", TAB / "escalas_anidadas_aleatorio.csv"),
}
GLOB = TAB / "global_optimismo.csv"
#: en el global la linea base equivalente a la chilena es la de coordenadas CON elevacion
GLOB_NULO = "coords_elev"
EXT = ["global", "national", "regional", "local"]
VENT = {"national": "nacional", "regional": "regional", "local": "local"}


def chile(archivo: Path) -> pd.Series:
    """`R2` medio de la linea base por ventana, sobre las facetas del paper."""
    d = pd.read_csv(archivo)
    d = d[d.faceta.isin(FP.ORDEN)]
    if not len(d):
        raise SystemExit(f"{archivo.name}: ninguna faceta del paper")
    return d.groupby("ventana").R2_nulo.mean()


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fuente", choices=tuple(PARES), default="completo",
                    help="`completo` usa todas las parcelas de cada ventana; "
                         "`submuestreado` usa el n comun de 400, que desactiva los bloques")
    a_ = ap.parse_args()
    BLOQ, ALEA = PARES[a_.fuente]
    for f in (BLOQ, ALEA):
        if not f.exists():
            raise SystemExit(f"falta {f.name}; correr scripts/136_escalas_anidadas.py "
                             f"{'--n 0 ' if a_.fuente == 'completo' else ''}--folds ...")
    bl, al = chile(BLOQ), chile(ALEA)
    n_vent = (pd.read_csv(BLOQ).groupby("ventana").n.max().to_dict())
    g = pd.read_csv(GLOB)
    g = g[g.conjunto == GLOB_NULO]
    if not len(g):
        raise SystemExit(f"{GLOB.name}: sin el conjunto {GLOB_NULO}")

    # Las facetas de cada corrida chilena tienen que coincidir, o las dos series promedian
    # conjuntos distintos y el salto vertical mezcla protocolo con composicion de la media.
    fb = set(pd.read_csv(BLOQ).faceta) & set(FP.ORDEN)
    fa = set(pd.read_csv(ALEA).faceta) & set(FP.ORDEN)
    if fb != fa:
        print(f"  [AVISO] las dos corridas chilenas no cubren las mismas facetas:\n"
              f"          solo en bloques:   {sorted(fb - fa)}\n"
              f"          solo en aleatorio: {sorted(fa - fb)}\n"
              f"          la media se toma sobre la INTERSECCION ({len(fb & fa)} facetas).")
        comun = fb & fa
        bl = (pd.read_csv(BLOQ).pipe(lambda d: d[d.faceta.isin(comun)])
              .groupby("ventana").R2_nulo.mean())
        al = (pd.read_csv(ALEA).pipe(lambda d: d[d.faceta.isin(comun)])
              .groupby("ventana").R2_nulo.mean())

    y_al = [g.R2_aleatorio.mean()] + [al[VENT[e]] for e in EXT[1:]]
    y_bl = [g.R2_bloques20.mean()] + [bl[VENT[e]] for e in EXT[1:]]

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    # El area entre las dos series ES el optimismo: se sombrea para que se lea como cantidad
    # y no como dos curvas que casualmente no se tocan.
    ax.fill_between(range(4), y_bl, y_al, color=fg.NEUTRAL["hair"], alpha=0.55, lw=0,
                    zorder=1)
    h_al = fg.ladder(ax, y_al, EXT, dash=(0, (1, 1.6)), label="random folds")
    h_bl = fg.ladder(ax, y_bl, EXT, dash="-", label="20 km blocks")
    for x, (a, b) in enumerate(zip(y_al, y_bl)):
        ax.annotate(f"{a - b:+.2f}".replace("-", "−"), xy=(x, (a + b) / 2),
                    xytext=(5, 0), textcoords="offset points", fontsize=6,
                    color=fg.NEUTRAL["zero"], va="center")
    ax.axhline(0, color=fg.NEUTRAL["zero"], lw=0.8, ls="--", zorder=0)
    # la linea separa el inventario independiente de las tres ventanas anidadas del mismo
    ax.axvline(0.5, color=fg.NEUTRAL["grid"], lw=0.9, ls=(0, (3, 2)), zorder=0)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["180$^\\circ$\n(sPlotOpen)", "24.3$^\\circ$", "8.0$^\\circ$",
                        "2.0$^\\circ$"])
    ax.set_xlim(-0.45, 3.45)
    ax.set_xlabel("latitudinal extent")
    ax.set_ylabel("$R^2$ of the location baseline\n(pooled)")
    ax.legend(handles=[h_al, h_bl], frameon=False, fontsize=6.5, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fg.save_figure(fig, f"fig07b_optimismo_escalas_{a_.fuente}", FIG, also_png=True)

    print("R2 DE LA LINEA BASE DE UBICACION, POR EXTENSION Y PROTOCOLO\n")
    print(f"  {'extension':12s} {'aleatorio':>10s} {'bloques':>9s} {'optimismo':>10s}")
    for e, a, b in zip(EXT, y_al, y_bl):
        print(f"  {e:12s} {a:10.3f} {b:9.3f} {a - b:10.3f}")
    print(f"\n  n por ventana: {n_vent}  (global: sPlotOpen, 13.389 parcelas)")
    if a_.fuente == "submuestreado":
        print("  [AVISO] con n comun de 400 el bloque de 20 km queda con ~1,6 parcelas y el\n"
              "          protocolo que se quiere medir esta desactivado. Leer la forma, no\n"
              "          la magnitud.")
    print(f"  -> {FIG}/fig07b_optimismo_escalas_{a_.fuente}.pdf")


if __name__ == "__main__":
    main()
