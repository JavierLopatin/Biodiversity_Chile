#!/usr/bin/env python3
"""Lo que la validacion aleatoria le regala a cada modelo, y lo que le regala al nulo.

La premisa del paper --que un R2 alto no distingue haber aprendido ecologia de haber aprendido
donde esta la parcela-- esta hoy argumentada en prosa y no se ve en ninguna figura. Esta lo
muestra con los numeros que ya estaban en `results/tables/optimism_gap.csv`: cada modelo
evaluado con los mismos pliegues, cambiando solo COMO se arman.

El panel a es el equivalente de la figura 4 de Ploton, que contrasta CV aleatoria contra CV
espacial, pero en vez de dos nubes de observado-contra-predicho pone cada par
(modelo, faceta) como un punto: eje x su R2 aleatorio, eje y su R2 por bloques de 20 km. La
diagonal es la igualdad; todo cae debajo. Lo que la figura de Ploton no puede mostrar, porque
el no lo tenia como modelo candidato, es donde cae la LINEA BASE DE UBICACION -- y cae en medio
de la nube, no abajo. Tres coordenadas no parecen un mal modelo bajo validacion aleatoria;
parecen uno bueno.

El mismo panel lleva el estudio global (sPlotOpen, 13.389 parcelas, 9 variables x 5 conjuntos
de predictores) con marcador hueco. Van en los MISMOS ejes y no en un panel aparte porque los
dos ejes son R2 bajo los dos esquemas: eso es comparable entre inventarios, aunque los puntos
no lo sean entre si. Lo que replica es la forma --todo debajo de la diagonal, la linea base
adentro de la nube-- en un dominio dos ordenes de magnitud mas grande.

El panel b sigue solo a la linea base, por faceta, a traves de los tres esquemas de pliegues.
Ese panel no lleva global: el esquema por ventana de censo no tiene analogo en sPlotOpen.

Uso:
    python scripts/140_figura_optimismo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables" / "optimism_gap.csv"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

from biodiv import figures as fg              # noqa: E402

# El panel a tiene DOS dimensiones a la vez: la extension (Chile contra la replica global) y
# el papel de la serie (diseno contra linea base). Poner el papel en la FORMA no funciona:
# las formas del registro ya estan tomadas por las extensiones --- circulo es national, rombo
# es global --- asi que un punto global de diseno salia como circulo morado y una linea base
# nacional como rombo verde, o sea cada punto llevaba la forma de la OTRA extension. Las dos
# dimensiones se pisaban y la leyenda tenia cuatro entradas con dos colores y dos formas
# cruzadas.
#
# Ahora la extension se queda con sus dos canales del registro --- COLOR y FORMA, iguales que
# en las Figs. 1, 3 y 6 --- y el papel se va a un canal libre: la linea base lleva un HALO
# oscuro detras del marcador. Un halo no compite con ningun otro canal, funciona igual sobre
# marcador lleno (national) que hueco (global), y dice lo que tiene que decir: la linea base
# no es otra serie, es un punto senalado dentro de la misma nube.
NAC = fg.EXTENT["national"]["color"]
GLO = fg.EXTENT["global"]["color"]
MK_NAC = fg.EXTENT["national"]["marker"]
MK_GLO = fg.EXTENT["global"]["marker"]
#: El halo: mismo marcador, un poco mas grande, en la tinta neutra del cero. Fino a
#: proposito --- con un anillo grueso las 18 lineas base globales se comian la nube de
#: diseno, que es el fondo contra el que hay que leerlas.
HALO = fg.NEUTRAL["zero"]
#: El panel b es todo extension nacional, asi que los tres esquemas de fold se separan por
#: luminosidad del verde nacional mas marcador, nunca por un color de otra extension.
C_RANDOM, C_VENTANA, C_BLOQUE = fg.shades("national", 3)[::-1]
GREY, DARK = fg.NEUTRAL["grid"], fg.NEUTRAL["zero"]
NULO = "B03_coords"
GLOB = ROOT / "results" / "tables" / "global_optimismo.csv"
#: en el global la linea base son los dos conjuntos de coordenadas; el resto es diseno
GLOB_NULO = ("coords", "coords_elev")
DPI = 300
#: los nombres cortos de `optimism_gap` no llevan el sufijo `_unified` del resto del proyecto
LAB = {"hill_q0": "Richness $q_0$", "hill_q1": "Hill $q_1$", "hill_q2": "Hill $q_2$",
       "lcbd_pa": "LCBD (p/a)", "lcbd_cover": "LCBD (cover)", "dark_n": "Dark diversity",
       "pcoa1_pa": "PCoA 1 (p/a)", "pcoa2_pa": "PCoA 2 (p/a)",
       "pcoa1_cover": "PCoA 1 (cover)", "pcoa2_cover": "PCoA 2 (cover)",
       "mpd": "MPD", "mntd": "MNTD", "ses_pd": "SES PD",
       "ses_mpd": "SES MPD", "ses_mntd": "SES MNTD"}
ESQ = [("kfold5_random", "random"), ("kfold5_window", "by census window"),
       ("kfold5_block20", "20 km blocks")]
# El estilo y la codificacion visual vienen del registro de `biodiv.figures`, no de
# constantes locales: cada script tenia sus propios hex y su propio cuerpo de letra, y
# derivaban. Nature Communications pide Arial/Helvetica y 5--8 pt al tamano de impresion.
fg.set_paper_style()

def main() -> None:
    d = pd.read_csv(TAB)
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(10.6, 4.9),
                                   gridspec_kw=dict(wspace=0.26, width_ratios=[1, 1.15]))

    # --- a: aleatoria contra bloques, todo par (modelo, faceta) ---
    # Fuera los objetivos de PCoA: el texto principal usa una sola ordenacion, y verlos aqui
    # era la via por la que PCoA seguia apareciendo pese a estar en el suplemento.
    d = d[~d.target.str.startswith("pcoa")]
    p = d.dropna(subset=["kfold5_random", "kfold5_block20"])
    otros, nulo = p[p.run_id != NULO], p[p.run_id == NULO]
    lim = (min(p.kfold5_random.min(), p.kfold5_block20.min()) - 0.04,
           max(p.kfold5_random.max(), p.kfold5_block20.max()) + 0.04)
    axa.plot(lim, lim, "-", color=DARK, lw=1.0)
    # Puntos mas grandes: al sacar los objetivos de PCoA la nube quedo con menos puntos y
    # a s=9 se leia como ruido en vez de como una distribucion.
    axa.scatter(otros.kfold5_random, otros.kfold5_block20, s=26, color=NAC, alpha=0.34,
                lw=0, zorder=2, marker=MK_NAC)
    # el halo va primero y mas grande: queda como anillo oscuro alrededor del marcador
    axa.scatter(nulo.kfold5_random, nulo.kfold5_block20, s=74, color=HALO, zorder=3,
                marker=MK_NAC, lw=0)
    axa.scatter(nulo.kfold5_random, nulo.kfold5_block20, s=40, color=NAC, zorder=4,
                marker=MK_NAC, lw=0)

    # --- el global en los mismos ejes, hueco ---
    gl = pd.read_csv(GLOB)
    gn = gl[gl.conjunto.isin(GLOB_NULO)]
    gd = gl[~gl.conjunto.isin(GLOB_NULO)]
    axa.scatter(gd.R2_aleatorio, gd.R2_bloques20, s=26, fc="none", ec=GLO, lw=0.8,
                alpha=0.85, zorder=2, marker=MK_GLO)
    # hueco tambien aqui --- el relleno sigue diciendo "otro inventario" ---, asi que el halo
    # es un anillo oscuro POR FUERA del borde morado, no un relleno
    axa.scatter(gn.R2_aleatorio, gn.R2_bloques20, s=80, fc="none", ec=HALO, lw=1.0,
                marker=MK_GLO, zorder=3)
    axa.scatter(gn.R2_aleatorio, gn.R2_bloques20, s=40, fc="white", ec=GLO, lw=1.0,
                marker=MK_GLO, zorder=4)
    # Los limites se recalculan con el global dentro: sPlotOpen llega mas abajo en bloques
    # (lcbd_ecoregion con coordenadas da -0,035) y con los limites de Chile quedaba cortado.
    todos = pd.concat([p.kfold5_random, p.kfold5_block20, gl.R2_aleatorio, gl.R2_bloques20])
    lim = (todos.min() - 0.04, todos.max() + 0.04)
    axa.plot(lim, lim, "-", color=DARK, lw=1.0, zorder=1)
    axa.set_xlim(lim); axa.set_ylim(lim)
    axa.set_xlabel("$R^2$ under random 5-fold")
    axa.set_ylabel("$R^2$ under 20 km block CV")
    fg.panel(axa, "a")
    # La leyenda se lee en dos pasos y por eso va en dos bloques: primero QUE extension
    # (color y forma), despues QUE papel (halo). Cuatro entradas sueltas con dos colores
    # cruzados contra dos formas era justo lo que no se entendia.
    axa.legend(handles=[
        Line2D([], [], marker=MK_NAC, color=NAC, ls="none", ms=5, alpha=0.6,
               label=f"national: design × response ({len(otros):,})"),
        Line2D([], [], marker=MK_NAC, color=NAC, ls="none", ms=5.6, mec=HALO, mew=1.5,
               label=f"national: location baseline ({len(nulo):,})"),
        Line2D([], [], marker=MK_GLO, mfc="none", mec=GLO, ls="none", ms=5, mew=0.9,
               label=f"global: design × response ({len(gd):,})"),
        Line2D([], [], marker=MK_GLO, mfc="white", mec=HALO, ls="none", ms=5.6, mew=1.5,
               label=f"global: location baseline ({len(gn):,})"),
        Line2D([], [], color=DARK, lw=1.0, label="equal performance")],
        loc="upper left", frameon=False, fontsize=8, labelspacing=0.72,
        handletextpad=0.9)

    # --- b: solo el nulo, faceta por faceta, a traves de los tres esquemas ---
    # Fila por faceta y no linea por faceta: con nueve lineas las etiquetas del extremo
    # derecho se superponian donde los esquemas convergen, que es la mitad de la figura.
    n = d[d.run_id == NULO].dropna(subset=[c for c, _ in ESQ]).sort_values("kfold5_block20")
    MK = {"kfold5_random": ("o", C_RANDOM), "kfold5_window": ("s", C_VENTANA),
          "kfold5_block20": ("D", C_BLOQUE)}
    for i, (_, r) in enumerate(n.iterrows()):
        axb.plot([r[ESQ[0][0]], r[ESQ[-1][0]]], [i, i], "-", color=NAC, lw=1.2, alpha=0.35,
                 zorder=0)
        for col, _ in ESQ:
            mk, c = MK[col]
            axb.plot(r[col], i, mk, color=c, ms=6 if mk == "D" else 5,
                     mec="white", mew=0.6)
    axb.set_yticks(range(len(n)))
    axb.set_yticklabels([LAB.get(t, t) for t in n.target])
    axb.axvline(0, color=GREY, lw=0.8, ls=":")
    axb.grid(axis="y", color=GREY, alpha=0.18, lw=0.6)
    axb.set_xlabel("$R^2$ of the location baseline")
    fg.panel(axb, "b")
    axb.legend(handles=[Line2D([], [], marker=MK[c][0], color=MK[c][1], ls="none", ms=6,
                               label=l) for c, l in ESQ],
               loc="lower right", frameon=False, fontsize=7)
    for ax in (axa, axb):
        ax.spines[["top", "right"]].set_visible(False)

    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig07_optimismo.{ext}", dpi=DPI, bbox_inches="tight")
    print(f"-> {FIG}/fig07_optimismo.pdf")
    print(n[["target"] + [c for c, _ in ESQ]].round(3).to_string(index=False))
    print(f"\noptimismo medio (aleatorio - bloques): "
          f"Chile {(p.kfold5_random - p.kfold5_block20).mean():.3f} sobre {len(p)} puntos, "
          f"global {gl.optimismo.mean():.3f} sobre {len(gl)}")
    print("global, linea base:\n" + gn.groupby("conjunto")[["R2_aleatorio", "R2_bloques20"]]
          .mean().round(3).to_string())

if __name__ == "__main__":
    main()
