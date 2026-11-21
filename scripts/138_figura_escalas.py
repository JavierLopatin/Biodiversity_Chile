#!/usr/bin/env python3
"""El margen a tres extensiones anidadas, contra las dos lineas base.

La objecion natural al resultado del paper es que el margen es chico porque la linea base es
demasiado buena, y que es demasiado buena porque 24 grados de latitud son casi todo el
gradiente. Si eso fuera asi, achicar la extension deberia hacer crecer el margen. No crece:
contra UBICACION va 0,022 / 0,020 / 0,013 de nacional a local, y contra CLIMA 0,021 / 0,018 /
0,010. La extension no es lo que mantiene chico al margen -- si acaso, lo achica.

Un panel por linea base, con las mismas filas y los mismos tres marcadores de ventana, para
que la comparacion que el paper hace en todas sus figuras --sobre que se mide el margen-- se
lea tambien aqui. Lo que la version anterior ponia en el panel derecho (donde cae cada
extension, de la linea base al diseno) sale por los numeros que el script imprime: con dos
lineas base, tres ventanas y diecisiete facetas ese panel ya no se puede leer.

Las tres ventanas salen todas de Living Trees, con el mismo n por faceta (`scripts/136`), y el
diseno es el mismo en las dos corridas: solo cambia el sustraendo. El script lo verifica.

El panel c cierra la escalera con el cuarto peldano: el margen del estudio global a 180 grados,
0,055 sobre ubicacion y 0,026 sobre clima. NO es un punto mas de la misma curva --otro
inventario, otras 9 variables, bloques de 20 km en vez de submuestreo por ventana-- y por eso
va separado por una linea y con marcador hueco. Lo que dice es lo unico que puede decir, y
alcanza: entre 2 y 180 grados, dos ordenes de magnitud de dominio, el margen sobre clima se
queda en torno a 0,02.

Uso:
    python scripts/138_figura_escalas.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables" / "escalas_anidadas.csv"
TAB_CLI = ROOT / "results" / "tables" / "escalas_anidadas_clima.csv"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

from biodiv import figures as fg              # noqa: E402
from biodiv import facetas_paper as FP          # noqa: E402

DPI = 300
DARK, GREY = fg.NEUTRAL["zero"], fg.NEUTRAL["grid"]
#: ventana -> (color, marcador, etiqueta)
#: Del registro de `biodiv.figures`: color, marcador y rotulo por extension, los mismos
#: en todas las figuras del paper.
VENT = {es: (fg.EXTENT[en]["color"], fg.EXTENT[en]["marker"], fg.EXTENT[en]["label"])
        for es, en in (("nacional", "national"), ("regional", "regional"),
                       ("local", "local"))}
#: el peldano global, de `145_figura_global`: amb+lsat contra coords_elev y contra ambiental,
#: bloques de 20 km, que es el tamano de bloque del resto del paper
GLOB = (ROOT / "results" / "tables" / "global_rf_sweep.csv",
        ROOT / "results" / "tables" / "global_coords_elev.csv")
GLOB_COLOR = fg.EXTENT["global"]["color"]
GLOB_MARKER = fg.EXTENT["global"]["marker"]
# El estilo y la codificacion visual vienen del registro de `biodiv.figures`, no de
# constantes locales: cada script tenia sus propios hex y su propio cuerpo de letra, y
# derivaban. Nature Communications pide Arial/Helvetica y 5--8 pt al tamano de impresion.
fg.set_paper_style()

def carga() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Las dos corridas, verificando que comparten diseno y sorteos.

    Cada ventana se evalua sobre `draw` submuestras; si una de las dos corridas se repitiera
    con otra semilla, los sorteos dejarian de coincidir y los dos margenes dejarian de ser
    restas del mismo minuendo. Mejor que falle aqui que en la leyenda.
    """
    k = ["faceta", "ventana", "draw"]
    g, c = pd.read_csv(TAB), pd.read_csv(TAB_CLI)
    m = g.merge(c[k + ["R2_diseno", "n_evaluado"]], on=k, suffixes=("", "_cli"))
    assert len(m) == len(g) == len(c), f"corridas desapareadas: {len(g)}, {len(c)}, {len(m)}"
    for col in ("R2_diseno", "n_evaluado"):
        dif = (m[col] - m[f"{col}_cli"]).abs().max()
        assert dif < 1e-12, f"{col} difiere entre corridas (max {dif}): no es el mismo diseno"
    return g, c


def peldano_global() -> dict[str, float]:
    """El margen global a 20 km contra las dos lineas base.

    Contra UBICACION se usa `coords_elev` y no `coords`: la linea base de este paper lleva
    elevacion, y compararla contra dos coordenadas sin elevacion inflaria el peldano global.
    """
    sweep, ce = (pd.read_csv(f) for f in GLOB)
    g = {"clima": sweep[(sweep.modelo == "amb+lsat") & (sweep.nulo == "ambiental")
                        & (sweep.km == 20)].margen.mean(),
         "ubicacion": ce[(ce.modelo == "amb+lsat") & (ce.nulo == "coords_elev")
                         & (ce.km == 20)].margen.mean()}
    assert all(pd.notna(v) for v in g.values()), f"peldano global incompleto: {g}"
    return g


def panel_escalera(ax, d: pd.DataFrame, dc: pd.DataFrame) -> None:
    """Las cuatro extensiones en un eje, el margen medio en el otro."""
    gl = peldano_global()
    orden = ["global", "nacional", "regional", "local"]
    grados = {"global": "180°", "nacional": "24.3°", "regional": "8.0°", "local": "2.0°"}
    # El eje x es la extension, asi que el color NO lo pone la serie: cada punto lleva el color
    # y el marcador de su propia extension y las dos lineas base se separan por el trazo. Ver
    # `fg.ladder`, que es la regla para los paneles donde la extension es el eje.
    EXT = ["global", "national", "regional", "local"]
    handles = []
    for t, base, lab in ((d, "ubicacion", "over location"), (dc, "clima", "over climate")):
        m = t.groupby("ventana").margen.mean()
        y = [gl[base]] + [m[v] for v in orden[1:]]
        handles.append(fg.ladder(ax, y, EXT, dash=fg.BASELINE[base.replace("ubicacion",
                                "location").replace("clima", "climate")]["ls"], label=lab))
    # La linea separa lo que es la misma curva de lo que es otra cosa: a la izquierda un
    # inventario distinto, a la derecha tres ventanas del mismo con el mismo n.
    ax.axvline(0.5, color=GREY, lw=0.9, ls=(0, (3, 2)))
    ax.axhline(0, color=DARK, lw=1.0, ls="--")
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{grados[v]}\n(sPlotOpen)" if v == "global" else grados[v]
                        for v in orden])
    for t in ax.get_xticklabels()[:1]:
        t.set_color(GLOB_COLOR); t.set_fontsize(8)
    ax.set_xlim(-0.45, 3.35)
    ax.set_xlabel("latitudinal extent")
    ax.set_ylabel("mean margin")
    ax.set_title("c", loc="left", fontweight="bold")
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    d, dc = carga()
    # Los tres ejes de frecuencia (`FP.SUPLEMENTO`) salen de la tabla antes de promediar, no
    # solo del dibujo: si solo salieran del dibujo, los numeros que el script imprime --y que
    # el texto cita-- serian medias sobre veinte facetas y la figura mostraria diecisiete.
    d, dc = (t[t.faceta.isin(FP.ORDEN)].copy() for t in (d, dc))
    facetas = [f for f in FP.ORDEN if f in set(d.faceta)][::-1]
    y = {f: i for i, f in enumerate(facetas)}
    agg = lambda t: t.groupby(["faceta", "ventana"])[["margen"]].agg(["mean", "std"])
    g, gc = agg(d), agg(dc)

    fig, (axm, axn, axc) = plt.subplots(
        1, 3, figsize=(12.6, 0.34 * len(facetas) + 2.0),
        gridspec_kw=dict(wspace=0.08, width_ratios=[1, 1, 0.62]))
    axn.sharey(axm)
    axn.tick_params(labelleft=False)
    for vent, (col, mk, _) in VENT.items():
        off = {"nacional": 0.26, "regional": 0.0, "local": -0.26}[vent]
        for fac in facetas:
            for ax, t in ((axm, g), (axn, gc)):
                if (fac, vent) not in t.index:
                    continue
                r = t.loc[(fac, vent)]
                ax.errorbar(r[("margen", "mean")], y[fac] + off,
                            xerr=r[("margen", "std")], fmt=mk, color=col, ms=5,
                            elinewidth=0.9, capsize=0, mec="white", mew=0.5)

    panel_escalera(axc, d, dc)

    for ax in (axm, axn):
        ax.set_yticks(range(len(facetas)))
        ax.set_yticklabels([FP.LAB.get(f, f) for f in facetas])
        ax.axvline(0, color=DARK, lw=1.0, ls="--")
        ax.grid(axis="y", color=GREY, alpha=0.18, lw=0.6)
        ax.set_ylim(-0.8, len(facetas) - 0.2)
        ax.spines[["top", "right"]].set_visible(False)
    # Mismo rango de x en los dos paneles: con escalas propias, el margen sobre clima --mas
    # chico-- se veria igual de ancho que el de ubicacion y la comparacion se perderia.
    lo = min(axm.get_xlim()[0], axn.get_xlim()[0])
    hi = max(axm.get_xlim()[1], axn.get_xlim()[1])
    axm.set_xlim(lo, hi); axn.set_xlim(lo, hi)
    axm.set_xlabel("margin over the location baseline")
    axn.set_xlabel("margin over the climate baseline")
    axm.set_title("a", loc="left", fontweight="bold")
    axn.set_title("b", loc="left", fontweight="bold")

    # La leyenda va FUERA de los ejes: dentro pisaba las filas de Isomap, que es justo donde
    # las tres ventanas difieren.
    fig.legend(handles=[Line2D([], [], marker=mk, color=col, ls="none", ms=6, label=lab)
                        for col, mk, lab in VENT.values()],
               loc="lower center", bbox_to_anchor=(0.5, -0.035), ncol=3, frameon=False,
               fontsize=9.5, columnspacing=2.6, handletextpad=0.5)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig06_escalas_anidadas.{ext}", dpi=DPI, bbox_inches="tight")
    print(f"-> {FIG}/fig06_escalas_anidadas.pdf")
    print("peldano global a 20 km:", {k: round(v, 3) for k, v in peldano_global().items()})
    orden = ["nacional", "regional", "local"]
    for nom, t in (("sobre ubicacion", d), ("sobre clima", dc)):
        print(f"\n{nom}  (n facetas por ventana: "
              f"{t.groupby('ventana').faceta.nunique().reindex(orden).to_dict()})")
        print(t.groupby("ventana")[["R2_nulo", "R2_diseno", "margen"]].mean()
              .reindex(orden).round(3).to_string())

if __name__ == "__main__":
    main()
