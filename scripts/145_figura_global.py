#!/usr/bin/env python3
"""La replica global: que sobrevive fuera de Chile, y cual comparacion depende del protocolo.

Panel a. El margen se mide sobre dos lineas base --coordenadas y clima-- y con dos modelos
--reflectancia sola y reflectancia con clima--, lo que da cuatro comparaciones posibles. El
barrido de tamano de bloque las separa: la que el paper reporta es la que menos se mueve, y la
que mas se mueve es la reflectancia sola contra coordenadas, que varia once veces. Es el
argumento de que la linea base climatica mide una propiedad de los PREDICTORES y la geografica
una propiedad del PROTOCOLO, y es independiente del de estabilidad de rangos.

Panel b. El orden entre familias a 100 km, que es el que hay que comparar con Chile: la
composicion y la estructura filogenetica arriba, la riqueza abajo.

Los datos los produjo la otra maquina; aqui se leen de una copia con procedencia anotada.

Uso:
    python scripts/145_figura_global.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biodiv import figures as fg              # noqa: E402

TAB = ROOT / "results" / "tables" / "global_rf_sweep.csv"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

DPI = 300
DARK, GREY = fg.NEUTRAL["zero"], fg.NEUTRAL["grid"]
#: (modelo, nulo) -> (color, marcador, etiqueta)
#: Mismo modelo, tres lineas base de informacion creciente, mas un caso extremo. Ordenadas
#: por estabilidad: cuanto mas informativa la linea base, menos depende el margen del
#: protocolo de validacion. Con las seis combinaciones posibles el panel se vuelve ilegible.
#: Las cuatro series viven a UNA sola extension, la global, asi que el color es el de esa
#: extension y lo que las separa es el marcador mas la luminosidad. La luminosidad codifica
#: el DISENO (oscuro = reflectancia + clima, claro = reflectancia sola) y el marcador la
#: LINEA BASE, con las formas del registro. Una rampa de cuatro no seria segura bajo
#: dicromacia (dE = 10,6), una de dos si (dE = 33).
_OSCURO, _CLARO = fg.shades("global", 2)
SERIES = {("amb+lsat", "ambiental"):   (_OSCURO, fg.BASELINE["climate"]["marker"],
                                        "over climate"),
          ("amb+lsat", "coords_elev"): (_OSCURO, "s", "over location + elevation"),
          ("amb+lsat", "coords"):      (_OSCURO, fg.BASELINE["location"]["marker"],
                                        "over location"),
          ("landsat", "coords"):       (_CLARO, fg.BASELINE["reflectance"]["marker"],
                                        "reflectance alone, over location")}
LAB = {"hill_q0": "Richness $q_0$", "hill_q1": "Hill $q_1$", "fd_dis": "FDis",
       "fd_eve": "FEve", "fd_div": "FDiv", "mpd_abund": "MPD", "mntd_abund": "MNTD",
       "gdum_uniqueness": "GDUM uniqueness", "lcbd_ecoregion": "LCBD (ecoregion)"}
KM_PANEL_B = 100
# El estilo y la codificacion visual vienen del registro de `biodiv.figures`, no de
# constantes locales: cada script tenia sus propios hex y su propio cuerpo de letra, y
# derivaban. Nature Communications pide Arial/Helvetica y 5--8 pt al tamano de impresion.
fg.set_paper_style()


def main() -> None:
    d = pd.read_csv(TAB)
    ce = pd.read_csv(ROOT / "results" / "tables" / "global_coords_elev.csv")
    d = pd.concat([d, ce[ce.faceta != "MEDIA_9"]], ignore_index=True)
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(12.4, 4.9),
                                   gridspec_kw=dict(wspace=0.3, width_ratios=[1.05, 1]))

    rangos = {}
    for (mod, nulo), (col, mk, lab) in SERIES.items():
        t = d[(d.modelo == mod) & (d.nulo == nulo)].groupby("km").margen.mean()
        axa.plot(t.index, t.to_numpy(), mk + "-", color=col, ms=5, lw=1.6, label=lab)
        rangos[lab] = t.max() - t.min()
        axa.annotate(f"range {t.max() - t.min():.3f}", xy=(1000, t.iloc[-1]),
                     xytext=(6, 0), textcoords="offset points", fontsize=7.5, color=col,
                     va="center")
    axa.axhline(0, color=DARK, lw=1.0, ls="--")
    axa.set_xscale("log")
    axa.set_xticks(sorted(d.km.unique()))
    axa.set_xticklabels([f"{k:g}" for k in sorted(d.km.unique())])
    axa.set_xlabel("block size (km)")
    axa.set_ylabel("mean margin over nine response variables")
    axa.set_title("a",
                  loc="left", fontweight="bold", fontsize=10)
    axa.legend(frameon=False, fontsize=8, loc="upper left", title="margin of reflectance",
               title_fontsize=8)
    axa.spines[["top", "right"]].set_visible(False)

    t = d[(d.modelo == "amb+lsat") & (d.nulo == "ambiental") & (d.km == KM_PANEL_B)]
    t = t.sort_values("margen").reset_index(drop=True)
    for i, r in t.iterrows():
        sig = r.q < 0.05 and r.margen > 0
        c = fg.EXTENT["global"]["color"] if sig else GREY
        axb.plot([r.margen_lo, r.margen_hi], [i] * 2, "-", color=c, lw=1.5, alpha=0.6)
        axb.plot(r.margen, i, "o", color=c, ms=6, mec="white", mew=0.7, zorder=3)
        if sig:
            axb.annotate("*", xy=(r.margen_hi, i), xytext=(4, -3.5),
                         textcoords="offset points", fontsize=12, color=c)
    axb.set_yticks(range(len(t)))
    axb.set_yticklabels([LAB.get(f, f) for f in t.faceta])
    axb.axvline(0, color=DARK, lw=1.1, ls="--")
    axb.grid(axis="y", color=GREY, alpha=0.16, lw=0.6)
    axb.set_xlabel("gain over the climate baseline")
    axb.set_title("b", loc="left",
                  fontweight="bold")
    axb.spines[["top", "right"]].set_visible(False)

    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig09_global.{ext}", dpi=DPI, bbox_inches="tight")
    print(f"-> {FIG}/fig09_global.pdf")
    print("rango del margen a traves del tamano de bloque:")
    for lab, r in sorted(rangos.items(), key=lambda kv: kv[1]):
        print(f"  {lab:38s} {r:.3f}")


if __name__ == "__main__":
    main()
