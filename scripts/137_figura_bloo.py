#!/usr/bin/env python3
"""El margen contra el radio de exclusion: lo que B-LOO responde y el block CV no.

La validacion cruzada por bloques de 20 km deja vecinos a 20 km de distancia dentro del
entrenamiento. Si lo que el modelo explota es autocorrelacion espacial, eso basta para
sostener un R2. El leave-one-out con buffer de \\citet{ploton2020spatial} lo ataca de frente:
excluye del entrenamiento TODO lo que caiga a menos de r kilometros de la parcela de test, y
barre r. La caida de R2 con r mide cuanto del acierto venia de la vecindad.

La fila de arriba reproduce ese diagnostico para el diseno y para las dos lineas base. La de
abajo es la pregunta del paper, que la de arriba no contesta: no si el R2 cae --cae siempre--
sino si la DIFERENCIA entre el diseno y la linea base sobrevive. Un margen que se desvanece
con r diria que la reflectancia solo aportaba vecindad; un margen plano diria que aporta algo
que la linea base no tiene a ninguna distancia.

Las dos lineas base se separan justo aqui, y en direcciones opuestas. Contra UBICACION el
margen tiene maximo interior --crece de 0 a 20-30 km y se cae a 80-- asi que parte de lo que
la reflectancia agrega sobre tres coordenadas es vecindad. Contra CLIMA no decae: va de 0,013
a radio cero a 0,036 a 80 km, empujado por la unicidad composicional (0,007 a 0,087). Excluir
vecinos no erosiona lo que la reflectancia agrega sobre el clima.

El diseno es EL MISMO en las dos corridas --mismas parcelas de test, mismo entrenamiento,
misma semilla-- asi que las dos curvas de margen difieren solo en el sustraendo. El script lo
verifica antes de dibujar.

Uso:
    python scripts/137_figura_bloo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables" / "bloo_cv.csv"
TAB_CLI = ROOT / "results" / "tables" / "bloo_cv_clima.csv"
SINT = ROOT / "results" / "tables" / "sintesis_lenoso_resumen.csv"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

from biodiv import figures as fg              # noqa: E402
from biodiv import facetas_paper as FP          # noqa: E402

#: el color dice CONTRA QUE se mide, igual que en la figura conceptual y en la de dos
#: preguntas: azul el diseno, gris oscuro la ubicacion, naranja el clima. Por eso el margen
#: sobre ubicacion es oscuro y el margen sobre clima es naranja, en vez de un rojo generico.
# Las dos lineas base comparten el panel de abajo a una sola extension, asi que se separan
# por luminosidad del color nacional mas trazo y marcador: oscuro = ubicacion, claro =
# clima. La rampa de dos pasa dE = 47 bajo las tres dicromacias.
BLUE, ORANGE = fg.shades("national", 2)
GREY, DARK = fg.NEUTRAL["grid"], fg.NEUTRAL["zero"]
DPI = 300
# El estilo y la codificacion visual vienen del registro de `biodiv.figures`, no de
# constantes locales: cada script tenia sus propios hex y su propio cuerpo de letra, y
# derivaban. Nature Communications pide Arial/Helvetica y 5--8 pt al tamano de impresion.
fg.set_paper_style()

def banda(ax, g, col, color, label, marcador):
    """Media sobre grupos con el rango como banda; los grupos son particiones de test, no
    replicas independientes, asi que la banda es dispersion entre particiones y no un
    intervalo de confianza."""
    m = g.groupby("radio_km")[col]
    x = sorted(g.radio_km.unique())
    ax.fill_between(x, m.min().reindex(x), m.max().reindex(x), color=color, alpha=0.16, lw=0)
    ax.plot(x, m.mean().reindex(x), marcador + "-", color=color, ms=4.5, lw=1.6, label=label)

def referencias() -> pd.DataFrame:
    """El R2 del k-fold por bloques de 20 km, AGRUPADO, para la misma representacion que el
    barrido (geomediana + clima + topografia). Va como linea horizontal, igual que la linea
    punteada de Ploton: ubica el numero titular del paper sobre la curva de radios. Tiene que
    ser el agrupado y no el centrado dentro de banda, porque el barrido tampoco centra."""
    s = pd.read_csv(SINT)
    s = s[s.representacion == "gm_clima"].drop_duplicates("faceta").set_index("faceta")
    return s[["R2", "R2_coords"]]

def carga() -> pd.DataFrame:
    """Las dos corridas en una sola tabla, una fila por (faceta, radio, grupo).

    El merge es la verificacion: si alguien vuelve a correr una de las dos con otra semilla u
    otro `--test`, las parcelas de test dejan de coincidir, el `R2_diseno` deja de ser el
    mismo y los dos margenes dejan de ser comparables. Mejor que falle aqui que en la leyenda.
    """
    k = ["faceta", "radio_km", "grupo"]
    g, c = pd.read_csv(TAB), pd.read_csv(TAB_CLI)
    d = g.merge(c[k + ["R2_diseno", "R2_nulo", "margen", "n_test", "n_train"]], on=k,
                suffixes=("", "_cli"))
    assert len(d) == len(g) == len(c), f"corridas desapareadas: {len(g)}, {len(c)}, {len(d)}"
    for col in ("R2_diseno", "n_test", "n_train"):
        dif = (d[col] - d[f"{col}_cli"]).abs().max()
        assert dif == 0, f"{col} difiere entre corridas (max {dif}): no son el mismo diseno"
    return d.rename(columns={"R2_nulo": "R2_nulo_geo", "margen": "margen_geo",
                             "R2_nulo_cli": "R2_nulo_cli", "margen_cli": "margen_cli"})


def main() -> None:
    d = carga()
    ref = referencias()
    facetas = [f for f in FP.ORDEN if f in set(d.faceta)]
    fig, axes = plt.subplots(2, len(facetas), figsize=(3.3 * len(facetas), 5.9),
                             sharex=True, gridspec_kw=dict(hspace=0.16, wspace=0.26))
    axes = axes.reshape(2, -1)

    for j, fac in enumerate(facetas):
        g = d[d.faceta == fac]
        a0, a1 = axes[0, j], axes[1, j]
        banda(a0, g, "R2_diseno", BLUE, "reflectance + climate", "o")
        banda(a0, g, "R2_nulo_geo", DARK, "location baseline", "s")
        banda(a0, g, "R2_nulo_cli", ORANGE, "climate baseline", "^")
        a0.axhline(0, color=GREY, lw=0.8, ls=":")
        if fac in ref.index:
            a0.axhline(ref.R2[fac], color=BLUE, lw=1.1, ls=(0, (5, 3)), alpha=0.75)
            a0.axhline(ref.R2_coords[fac], color=DARK, lw=1.1, ls=(0, (5, 3)), alpha=0.75)
        # El predictor de media del entrenamiento: el piso de la escala, muy por debajo de los
        # dos modelos. Va como anotacion y no como curva porque su valor a 80 km (hasta -0.17)
        # estiraria el eje y dejaria ilegible el panel de Isomap, que vive entre 0,85 y 0,92.
        med = g[g.radio_km == g.radio_km.max()].R2_media_entren.mean()
        a0.annotate(f"training mean: ${med:+.3f}$", xy=(0.97, 0.12), xycoords="axes fraction",
                    ha="right", fontsize=7.5, color=GREY)
        a0.set_title(FP.LAB.get(fac, fac))
        banda(a1, g, "margen_geo", DARK, "over location", "s")
        banda(a1, g, "margen_cli", ORANGE, "over climate", "^")
        a1.axhline(0, color=GREY, lw=1.0, ls="--")
        a1.set_xlabel("exclusion radius (km)")
        if j == 0:
            a0.set_ylabel("out-of-sample $R^2$")
            a0.plot([], [], ls=(0, (5, 3)), color=GREY, lw=1.1,
                    label="20\u2009km block CV")
            a1.set_ylabel("margin")
            a0.legend(frameon=False, fontsize=8, loc="upper right")
            a1.legend(frameon=False, fontsize=8, loc="upper left")
        for a in (a0, a1):
            a.spines[["top", "right"]].set_visible(False)

    # El tamano de entrenamiento es constante DENTRO de cada grupo -- lo fija el radio mayor--
    # pero cambia algo entre grupos, porque cada grupo sortea otras parcelas de test.
    lo, hi = d.n_train.min(), d.n_train.max()
    tam = f"{lo:,} plots" if lo == hi else f"{lo:,}\u2013{hi:,} plots"
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig05_bloo_radius.{ext}", dpi=DPI, bbox_inches="tight")
    print(f"-> {FIG}/fig05_bloo_radius.pdf  ({tam} de entrenamiento)")
    print(d.groupby(["faceta", "radio_km"])[["R2_diseno", "R2_nulo_geo", "margen_geo",
                                             "R2_nulo_cli", "margen_cli"]]
          .mean().round(3).to_string())
    print("\nmargen medio sobre las tres facetas, por radio:")
    print(d.groupby("radio_km")[["margen_geo", "margen_cli"]].mean().round(3).to_string())

if __name__ == "__main__":
    main()
