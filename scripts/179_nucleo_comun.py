#!/usr/bin/env python3
"""El nucleo comun: las cinco respuestas que existen en Chile y en sPlotOpen, lado a lado.

Decision del 2026-11-17. Chile mide 16 respuestas y sPlotOpen 9, y solo cinco tienen homologa
en los dos. Comparar medianas sobre conjuntos distintos no es una replicacion; comparar
respuesta por respuesta si. El criterio es mecanico --- "presente en ambos datasets" --- y los
conjuntos completos van al suplemento con su propia correccion.

    respuesta                    Chile                  sPlotOpen
    Richness                     hill_q0_unified        hill_q0
    Diversity, q = 1             td_inext_q1            hill_q1
    Mean phylogenetic distance   mpd_unified            mpd_abund
    Nearest-taxon distance       mntd_unified           mntd_abund
    Compositional uniqueness     lcbd_count_sorensen    gdum_uniqueness

HOMOLOGAS, NO IDENTICAS. La diversidad q1 chilena esta estandarizada por cobertura y la global
no; la unicidad chilena es LCBD sobre conteos y la global sale de un GDM. Metodos lo tiene
que decir.

Lo que se dibuja es el peldano que decide: reflectancia sobre posicion + clima, con
`max_features` ajustado por conjunto (`scripts/178` aqui, `scripts/17 --max-features tune` en
Biodiversity_Global). Intervalo: bootstrap pareado por bloques de 20 km. El asterisco es
q < 0.05 en la familia COMPLETA de cada dataset (16 x 5 en Chile, 9 x 4 en sPlotOpen), no en
una familia recortada al nucleo: recortar despues de mirar no puede comprar significancia.

No se dibuja una mediana del nucleo ni un Wilcoxon: con cinco respuestas no baja de p = 0.06.

Entradas:
    results/tables/escala_por_red_tuned.csv        Chile, estrato `todas`
    results/tables/escala_local_global_tuned.csv   copia de Biodiversity_Global, 57f0345
Salidas:
    results/tables/nucleo_comun_tuned.csv
    results/figures/fig_v4_08_nucleo.pdf y .png

Uso:
    python scripts/179_nucleo_comun.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from biodiv import figures as fg                                            # noqa: E402

TABLAS = RAIZ / "results" / "tables"
FIGS = RAIZ / "results" / "figures"

NUCLEO = {
    "Richness":                   ("hill_q0_unified", "hill_q0"),
    "Diversity, $q=1$":           ("td_inext_q1", "hill_q1"),
    "Mean phylogenetic distance": ("mpd_unified", "mpd_abund"),
    "Nearest-taxon distance":     ("mntd_unified", "mntd_abund"),
    "Compositional uniqueness":   ("lcbd_count_sorensen", "gdum_uniqueness"),
}
#: rotulo del panel: (escala en la tabla chilena, escala en la global)
ESCALAS = {"Full extent": ("global", "extension"),
           "Within 10 km neighborhoods": ("10 km", "10km"),
           "Within 5 km neighborhoods": ("5 km", "5km")}
SERIES = {"chile": ("national", "Chile, two inventories"), "global": ("global", "Global, sPlotOpen")}


def tabla() -> pd.DataFrame:
    c = pd.read_csv(TABLAS / "escala_por_red_tuned.csv")
    c = c[(c.peldano == "sensor sobre ubicacion+clima") & (c.estrato == "todas")]
    g = pd.read_csv(TABLAS / "escala_local_global_tuned.csv")
    g = g[(g.peldano == "sensor sobre posicion+clima") & (g.bioma == "todos")]
    filas = []
    for resp, (fc, fgl) in NUCLEO.items():
        for rot, (ec, eg) in ESCALAS.items():
            a, b = c[(c.faceta == fc) & (c.escala == ec)], g[(g.faceta == fgl) & (g.escala == eg)]
            assert len(a) == 1 and len(b) == 1, (resp, rot, len(a), len(b))
            a, b = a.iloc[0], b.iloc[0]
            filas.append(dict(
                respuesta=resp, escala=rot,
                faceta_chile=fc, chile=a.delta, chile_lo=a.delta_lo, chile_hi=a.delta_hi,
                chile_q=a.q_delta, chile_n=int(a.n),
                faceta_global=fgl, **{"global": b.incremento}, global_lo=b.lo, global_hi=b.hi,
                global_q=b.q, global_n=int(b.n_parcelas)))
    t = pd.DataFrame(filas)
    t["procedencia"] = ("scripts/179_nucleo_comun.py; reflectancia sobre posicion+clima, "
                        "max_features ajustado; q de la familia completa de cada dataset")
    return t


def figura(t: pd.DataFrame) -> Path:
    fig, ejes = plt.subplots(1, 3, figsize=(7.1, 2.5), sharey=True, sharex=True)
    resp = list(NUCLEO)
    y0 = np.arange(len(resp))[::-1].astype(float)
    for ax, letra, esc in zip(ejes, "abc", ESCALAS):
        s = t[t.escala == esc].set_index("respuesta").loc[resp]
        ax.axvline(0, color=fg.NEUTRAL["zero"], lw=0.7, zorder=1)
        for k, (serie, (ext, rot)) in enumerate(SERIES.items()):
            y = y0 + (0.17 if k == 0 else -0.17)
            col = fg.EXTENT[ext]["color"]
            ax.hlines(y, s[f"{serie}_lo"], s[f"{serie}_hi"], color=col, lw=1.1, zorder=2)
            ax.plot(s[serie], y, label=rot, zorder=3, **fg.style(ext))
            for yi, hi, q in zip(y, s[f"{serie}_hi"], s[f"{serie}_q"]):
                if q < 0.05:
                    ax.text(hi + 0.006, yi - 0.03, "*", color=col, fontsize=9,
                            ha="left", va="center", fontweight="bold")
        ax.set_title(esc, fontsize=7, loc="right", color=fg.NEUTRAL["ink"])
        fg.panel(ax, letra)
        ax.xaxis.grid(True, color=fg.NEUTRAL["hair"], lw=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    ejes[0].set_yticks(y0, resp)
    ejes[0].set_ylim(-0.6, len(resp) - 0.4)
    ejes[0].set_xlim(-0.05, 0.185)
    ejes[1].set_xlabel(r"Increment in $R^2$ from reflectance, over location + climate")
    h, l = ejes[0].get_legend_handles_labels()
    ejes[0].legend(h, l, loc="upper right", handletextpad=0.3, borderaxespad=0.2,
                   fontsize=6.5)
    fig.subplots_adjust(wspace=0.08)
    return fg.save_figure(fig, "fig_v4_08_nucleo", FIGS, also_png=True)


def main() -> None:
    fg.set_paper_style()
    t = tabla()
    t.to_csv(TABLAS / "nucleo_comun_tuned.csv", index=False)
    pd.set_option("display.width", 220)
    print(t.drop(columns=["procedencia", "faceta_chile", "faceta_global"]).round(3).to_string(index=False))
    print("->", figura(t))


if __name__ == "__main__":
    main()
