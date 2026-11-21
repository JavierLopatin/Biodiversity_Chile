#!/usr/bin/env python3
"""Figura 1 del esqueleto v4: donde estan las parcelas y cual es la comparacion.

Es una variante de `scripts/147_figura1_nature.py`, no un reemplazo: aquel sigue sirviendo al
esqueleto v3. Reusa sus paneles de mapa por importacion --- el mosaico Blue Marble y el recorte
son codigo delicado y no conviene tener dos copias --- y reescribe los otros dos, porque v3 y
v4 organizan el estudio de forma distinta.

Que cambia y por que
--------------------
1. Panel b. v3 dibuja las TRES VENTANAS ANIDADAS, porque su hilo lee el resultado a cuatro
   extensiones. v4 manda esa escalera al suplemento y titula con la geometria del muestreo, asi
   que el panel dibuja las DOS REDES --- Parcelas-CL y Living Trees --- que son el contraste
   controlado de R1. Son 1.082 parcelas en 7,6 grados contra 2.020 en 24,3, o sea la red mas
   compacta es la mas agrupada, y eso se ve en el mapa.
2. Panel c. v3 enuncia DOS lineas base y el resultado "reportado a cuatro extensiones". v4
   tiene TRES lineas base --- la reflectancia sola es una de ellas, porque la pregunta es que
   agrega sobre la posicion --- y lee el margen a lo largo de los dos ejes que de verdad
   barre: la densidad del muestreo y el tamano de bloque. Las dos curvas del panel son datos,
   no caricatura: salen de `densidad_global.csv` y `global_rf_sweep.csv`.
3. El rotulo global. v3 dice "13.389 plots - 180 grados". La extension LATITUDINAL de esas
   parcelas es 125,0 grados (`splotopen_coordenadas.csv`, de -54,5 a 70,5), y 180 no
   corresponde a ninguna cantidad de la tabla. v4 usa 125,0, que es el numero que el resto del
   manuscrito cita.

Uso:
    python scripts/161_figura1_v4.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from biodiv import figures as fg  # noqa: E402

TABLAS = RAIZ / "results" / "tables"
FIGS = RAIZ / "results" / "figures"
DPI = 300


#: Cuerpo de la letra de panel en esta figura. Va por encima del `PANEL_SIZE` de 11 pt del
#: registro porque esta figura es mas ancha que una columna y a 11 pt la letra se perdia.
LETRA = 15


def _titulo(ax, letra: str, texto: str = "") -> None:
    """Solo la letra del panel.

    `texto` se acepta y se ignora a proposito, para que las llamadas sigan documentando que
    muestra cada panel sin imprimirlo: en una figura de diseno el rotulo descriptivo compite
    con la leyenda, que es donde el lector lo busca.
    """
    ax.set_title(letra, loc="left", fontweight="bold", fontsize=LETRA, color=INK, pad=6)


def _importar_147():
    """Los paneles de mapa de v3, por ruta: el modulo empieza con digito y no se puede importar."""
    ruta = RAIZ / "scripts" / "147_figura1_nature.py"
    spec = importlib.util.spec_from_file_location("fig1_v3", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V3 = _importar_147()
INK, SLATE, HAIR = V3.INK, V3.SLATE, V3.HAIR


# El panel b codifica el INVENTARIO, no la extension, y esa desviacion del registro es
# deliberada: Parcelas-CL y Living Trees no son ventanas de la escalera anidada --- pintarlas
# con el color de "regional" o "local" afirmaria que lo son --- sino dos redes que comparten la
# misma ventana nacional. El par se eligio del resto de Okabe-Ito, el que el registro NO gasta
# en las cuatro extensiones (#E69F00, #56B4E9, #009E73, #CC79A7), asi que ningun lector puede
# confundir una red con una extension.
#
# Antes el fondo era un mosaico Blue Marble en color verdadero, y eso forzaba un par
# amarillo/azul con filete oscuro: el unico que sobrevivia a la vez sobre vegetacion y sobre la
# nieve de la cordillera, que es justo donde se concentran las parcelas. Con base VECTORIAL el
# problema desaparece --- fondo gris claro, uniforme y controlado --- asi que el par pasa a dos
# tintas oscuras saturadas, sin filete: a 3,2 pt el contorno blanco se come el punto y el norte
# denso se lee mas claro que el sur disperso, que es al reves de lo que dice R1.
RED = {
    "parcelas_cl":  dict(color="#D55E00", etiqueta="Parcelas-CL",
                         detalle="1,082 plots · 7.6°\nnearest neighbor 0.15 km"),
    "living_trees": dict(color="#0072B2", etiqueta="Living Trees",
                         detalle="2,020 plots · 24.3°\nnearest neighbor 3.07 km"),
}

#: Division politica de Chile, para el fondo vectorial del panel b. El original son 98 MB y 6,1
#: millones de vertices --- dibujarlo entero tarda mas que el resto de la figura junta --- asi
#: que se recorta a la ventana y se simplifica a ~400 m UNA vez, por debajo del grosor de linea
#: a este tamano de impresion. La cache no se versiona (`data/*` esta en .gitignore) y se
#: reconstruye sola desde la fuente si falta.
DPA_FUENTE = Path("/Users/javierlopatin/Documents/geodatos/DPA_2023/REGIONES/REGIONES_v1.shp")
DPA_CACHE = RAIZ / "data" / "external" / "dpa_regiones" / "regiones_simpl.gpkg"


def regiones():
    """Las regiones de Chile recortadas al encuadre, desde la cache o desde la fuente."""
    import geopandas as gpd
    if DPA_CACHE.exists():
        return gpd.read_file(DPA_CACHE)
    if not DPA_FUENTE.exists():
        return None
    from shapely.geometry import box
    g = gpd.read_file(DPA_FUENTE).to_crs(4326)
    g = gpd.clip(g, box(V3.CHILE[0], V3.CHILE[2], V3.CHILE[1], V3.CHILE[3]))
    g = g[~g.is_empty].copy()
    g["geometry"] = g.simplify(0.004)
    DPA_CACHE.parent.mkdir(parents=True, exist_ok=True)
    g.to_file(DPA_CACHE, driver="GPKG")
    return g


# ---------------------------------------------------------------- paneles de mapa
def panel_mundo(ax, w) -> None:
    """El mapa global de v3, con el rotulo de extension corregido a la latitudinal."""
    V3.panel_mundo(ax, w)
    # v3 escribe "sPlotOpen - 13,389 plots" abajo a la izquierda; se le agrega la extension,
    # que es la cantidad que el texto de v4 cita y que el panel c de v3 daba mal.
    ax.annotate("125.0° of latitude", xy=(0.012, 0.11), xycoords="axes fraction",
                fontsize=7.6, color=fg.EXTENT["global"]["color"])
    _titulo(ax, "a", "An independent global replication")


def panel_chile(ax, w) -> None:
    """Las dos redes, no las tres ventanas anidadas, sobre base vectorial.

    Vectorial y no satelital a proposito. El mosaico en color verdadero competia con los
    puntos: la textura de la imagen tiene el mismo rango espacial que un muestreo agrupado, y
    el lector no podia separar "aqui hay muchas parcelas" de "aqui el terreno es brillante".
    Un fondo plano deja el agrupamiento --- que es el resultado de R1 --- como la unica
    estructura que el ojo encuentra en el panel.
    """
    # Tres tintas y nada mas: vecinos, Chile, y los limites regionales en blanco. Los paises
    # vecinos van mas claros que Chile para que el pais lea como figura y no como hueco.
    w.plot(ax=ax, color="#F6F6F4", ec="#EAEAE7", lw=0.35, zorder=0)
    reg = regiones()
    if reg is not None:
        # Chile va un escalon MAS OSCURO que los vecinos, no igual: con la misma tinta el pais
        # se lee como hueco y el lector pierde el unico contorno que importa en el panel.
        reg.plot(ax=ax, color="#DCDCD7", ec="white", lw=0.4, zorder=1)
        reg.dissolve().boundary.plot(ax=ax, color="#A6AEB6", lw=0.7, zorder=2)
    else:
        w.plot(ax=ax, color=V3.LAND, ec="white", lw=0.4, zorder=1)
    p = pd.read_parquet(RAIZ / "data" / "derived" / "plots_unified.parquet")

    # Dibujo de mayor a menor: 2.020 puntos encima de 1.082 esconderian la red chica,
    # que es justo la que el contraste de R1 necesita que se vea.
    for red in ["living_trees", "parcelas_cl"]:
        cfg, d = RED[red], p[p.source == red]
        ax.scatter(d.lon, d.lat, s=3.2, color=cfg["color"], alpha=0.9, lw=0,
                   ec="none", zorder=6)
        lo, hi = d.lat.min(), d.lat.max()
        # La barra del margen izquierdo dice cuanta latitud ocupa cada red. Es la unica forma
        # de ver en un mapa que una ocupa un tercio de lo que ocupa la otra.
        x = V3.CHILE[0] + (0.6 if red == "parcelas_cl" else 1.5)
        ax.plot([x, x], [lo, hi], color=cfg["color"], lw=3.4, solid_capstyle="butt", zorder=7,
                path_effects=[pe.withStroke(linewidth=5.2, foreground="white")])

    for i, (red, cfg) in enumerate(RED.items()):
        ax.annotate(cfg["etiqueta"], xy=(0.185, 0.972 - i * 0.052), xycoords="axes fraction",
                    fontsize=8.6, color=cfg["color"], fontweight="bold", zorder=8, va="top",
                    path_effects=[pe.withStroke(linewidth=2.6, foreground="white")])
    ax.set_xlim(*V3.CHILE[:2]); ax.set_ylim(*V3.CHILE[2:])
    ax.annotate(f"Chile · {len(p):,} plots pooled".replace(",", " "), xy=(0.05, 0.03),
                xycoords="axes fraction", fontsize=8.4, color=INK, fontweight="bold",
                path_effects=[pe.withStroke(linewidth=2.4, foreground="white")])
    V3.desnudo(ax)
    _titulo(ax, "b", "Two inventories, opposite geometries")


# ---------------------------------------------------------------- panel del analisis
def chispa(ax, x, y, w, h, ys, color, *, plano=False) -> None:
    """Una curva diminuta dentro del panel esquematico, dibujada con los datos reales."""
    ys = np.asarray(ys, dtype=float)
    lo, hi = float(np.min(ys)), float(np.max(ys))
    rng = max(hi - lo, 1e-9)
    if plano:                      # una curva plana tiene que VERSE plana, no reescalada
        lo, rng = 0.0, max(hi, 1e-9) * 1.45
    xs = x + np.linspace(0, w, len(ys))
    vs = y + (ys - lo) / rng * h
    ax.plot(xs, vs, color=color, lw=1.5, zorder=6, solid_capstyle="round")
    ax.plot(xs[[0, -1]], vs[[0, -1]], "o", color=color, ms=3.0, zorder=7)


def panel_analisis(ax) -> None:
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _titulo(ax, "c", "One comparison, read along two axes of the design")

    # --- el diseno
    V3.caja(ax, 0.01, 0.70, 0.205, 0.21, fc="white")
    ax.text(0.1125, 0.868, "Design", ha="center", fontsize=9, fontweight="bold", color=INK)
    ax.text(0.1125, 0.822, "reflectance + climate\n+ topography", ha="center", va="top",
            fontsize=7.4, color=INK, linespacing=1.3)
    if not V3.icono(ax, "satelite", 0.1125, 0.733):
        V3.mini_dispersión(ax, 0.035, 0.712, 0.155, 0.07, fg.EXTENT["national"]["color"])
    ax.text(0.1125, 0.675, "measured against", ha="center", fontsize=7.4, color=SLATE,
            style="italic")

    # --- las TRES lineas base. La tercera es la que v3 no declara.
    bases = [("Location", "lon, lat, elevation", INK, "ubicacion"),
             ("Climate", "climate + topography", fg.EXTENT["local"]["color"], "clima"),
             ("Reflectance\nalone", "no climate, no position", SLATE, "satelite")]
    for i, (nom, sub, col, ico) in enumerate(bases):
        y = 0.44 - i * 0.215
        V3.caja(ax, 0.01, y, 0.205, 0.175, color=col)
        ax.text(0.1125, y + 0.128, nom.replace("\n", " "), ha="center", fontsize=8.4,
                fontweight="bold", color=col)
        ax.text(0.1125, y + 0.062, sub, ha="center", va="center", fontsize=7.0, color=INK)
        V3.flecha(ax, (0.22, y + 0.088), (0.30, 0.50))
    V3.flecha(ax, (0.22, 0.80), (0.30, 0.56))

    # --- el margen
    V3.caja(ax, 0.30, 0.37, 0.165, 0.27, fc="white", color="#C0392B")
    ax.text(0.3825, 0.598, "Margin", ha="center", fontsize=9.5, fontweight="bold",
            color="#C0392B")
    ax.text(0.3825, 0.552, "difference in\nout-of-fold $R^2$", ha="center", va="top",
            fontsize=7.6, color=INK, linespacing=1.35)
    if not V3.icono(ax, "margen", 0.3825, 0.425):
        V3.mini_bloques(ax, 0.315, 0.39, 0.135, 0.095)

    ax.plot([0.505, 0.505], [0.06, 0.93], "-", color=HAIR, lw=1.0)

    # --- los dos ejes a lo largo de los cuales se lee, con datos reales
    agr = pd.read_csv(TABLAS / "densidad_global.csv")
    sw = pd.read_csv(TABLAS / "global_rf_sweep.csv")
    sw = sw[(sw.modelo == "amb+lsat") & (sw.nulo == "ambiental")]
    kms = sorted(sw.km.unique())

    dens = ["<0.5", "0.5-1", "1-2", "2-5", ">5"]
    def val(cant, conj, km):
        d = agr[(agr.cantidad == cant) & (agr.conjunto == conj) & (agr.km == km)]
        return d.set_index("densidad").valor.reindex(dens).values

    ejes = [
        dict(y=0.555, titulo="Sampling density", sub="5 classes, <0.5 to >5 km",
             curvas=[("optimism of the score", val("optimismo", "amb+lsat", "20"),
                      fg.EXTENT["global"]["color"], False),
                     ("margin", val("margen_ambiental", "amb+lsat", "20"), INK, True)]),
        dict(y=0.115, titulo="Spatial block size", sub="6 sizes, 20 to 1000 km",
             curvas=[(r"$R^2$ of the model", sw.groupby("km").R2_modelo.median().reindex(kms).values,
                      fg.EXTENT["global"]["color"], False),
                     ("margin", sw.groupby("km").margen.median().reindex(kms).values, INK, True)]),
    ]
    for e in ejes:
        y = e["y"]
        V3.caja(ax, 0.545, y, 0.44, 0.345, fc="white", color=HAIR)
        ax.text(0.565, y + 0.288, e["titulo"], fontsize=8.6, fontweight="bold", color=INK)
        ax.text(0.565, y + 0.248, e["sub"].replace("\n", " "), fontsize=7.0,
                color=SLATE, va="top")
        for k, (lab, ys, col, plano) in enumerate(e["curvas"]):
            cy = y + 0.118 - k * 0.105
            chispa(ax, 0.575, cy, 0.175, 0.068, ys, col, plano=plano)
            ax.text(0.772, cy + 0.034, lab, fontsize=7.2, color=col, va="center")
        V3.flecha(ax, (0.465, 0.50), (0.545, y + 0.17), color=HAIR, lw=0.9)

    ax.text(0.565, 0.925, "The score moves with the protocol. The margin does not.",
            fontsize=7.8, color=SLATE, style="italic")


def main() -> None:
    import geopandas as gpd
    w = gpd.read_file(V3.MUNDO)
    fig = plt.figure(figsize=(13.2, 7.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1.08], width_ratios=[1.95, 1],
                  hspace=0.16, wspace=0.08)
    fig.canvas.draw()
    panel_mundo(fig.add_subplot(gs[0, 0]), w)
    panel_chile(fig.add_subplot(gs[:, 1]), w)
    panel_analisis(fig.add_subplot(gs[1, 0]))
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"fig_v4_00_diseno.{ext}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"-> results/figures/fig_v4_00_diseno.pdf")


if __name__ == "__main__":
    main()
