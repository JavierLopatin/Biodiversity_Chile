#!/usr/bin/env python3
"""Figura 1, estilo Nature: donde se mide, que se compara, y a que escalas se repite.

Tres recursos tomados de las figuras conceptuales de Nature que sirvieron de modelo:

  - Letra de panel en negrita y titulo corto al lado, no dentro del dibujo.
  - Modulos de caja redondeada con un grafico diminuto adentro, en vez de cajas de texto.
  - La CASCADA DE ESCALAS: un marco pequeno por escala, para que la repeticion del mismo
    analisis se vea de un vistazo. Es lo que resuelve el problema de esta figura.

Decision importante: los graficos chicos del panel c son ESQUEMATICOS, no datos. Las cuatro
escalas no comparten metrica --las tres ventanas chilenas se evaluan con R2 agrupado y el
global con R2 dentro de estrato-- asi que dibujar numeros reales ahi invitaria a una
comparacion que la metrica no sostiene. Los modelos de Nature hacen lo mismo: sus series de
tiempo por escala son caricaturas que ilustran el diseno, y los datos van en las figuras de
resultados.

Uso:
    python scripts/147_figura1_nature.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
MUNDO = ROOT / "data" / "external" / "naturalearth_lowres" / "naturalearth_lowres.shp"
BLUE = ROOT / "data" / "external" / "bluemarble" / "land_shallow_topo_8192.tif"
GLOBAL = ROOT / "results" / "tables" / "splotopen_coordenadas.csv"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

from biodiv import figures as fg              # noqa: E402
from biodiv import svgicon                     # noqa: E402

DPI = 300
INK, SLATE, HAIR = "#2B2B2B", "#3B4A5A", "#B9C2CB"
LAND, SEA = "#E8E8E6", "white"
# Esta es la figura que le ENSENA al lector las cuatro extensiones, asi que sus colores tienen
# que ser exactamente los del registro: si aqui el global es purpura y en la Fig. 6 es otro
# color, la codificacion no ensena nada. `PALE` es el mismo color aclarado para los rellenos
# de los marcos, derivado y no escrito a mano.
ESCALA = {n.capitalize(): fg.EXTENT[n]["color"]
          for n in ("global", "national", "regional", "local")}
PALE = {n.capitalize(): fg.shades(n, 5)[-1]
        for n in ("global", "national", "regional", "local")}
VENTANAS = {"National": (-55.0, -30.6), "Regional": (-44.0, -36.0), "Local": (-41.0, -39.0)}
CHILE = (-77.5, -65.5, -57.0, -29.0)
# El estilo y la codificacion visual vienen del registro de `biodiv.figures`, no de
# constantes locales: cada script tenia sus propios hex y su propio cuerpo de letra, y
# derivaban. Nature Communications pide Arial/Helvetica y 5--8 pt al tamano de impresion.
fg.set_paper_style()


def basemap(ax, ext) -> bool:
    """Blue Marble recortada a la ventana. Dominio publico de NASA; ver PROCEDENCIA.md.
    Se recorta el arreglo en vez de pasar la imagen entera con `extent`, para no arrastrar
    8192x4096 por cada panel y para que el zoom de Chile salga nitido."""
    if not BLUE.exists():
        return False
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = np.asarray(Image.open(BLUE))
    h, w = im.shape[:2]
    x0 = int((ext[0] + 180) / 360 * w); x1 = int((ext[1] + 180) / 360 * w)
    y0 = int((90 - ext[3]) / 180 * h); y1 = int((90 - ext[2]) / 180 * h)
    ax.imshow(im[y0:y1, x0:x1], extent=[ext[0], ext[1], ext[2], ext[3]], zorder=0,
              interpolation="bilinear")
    return True


def titulo(ax, letra: str, texto: str) -> None:
    ax.set_title(letra, loc="left", fontweight="bold", fontsize=10.5,
                 color=INK, pad=6)


def caja(ax, x, y, w, h, color=HAIR, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.018",
                                fc=fc, ec=color, lw=1.0, zorder=3))


def flecha(ax, p0, p1, color=SLATE, lw=1.3):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=10, lw=lw,
                                 color=color, zorder=4, shrinkA=1, shrinkB=1))


# ---------------------------------------------------------------- paneles de mapa
def panel_mundo(ax, w) -> None:
    # Vectorial a proposito. La imagen satelital va solo en el zoom (panel b): a escala mundial
    # compite con los puntos y el panel deja de leerse como dato.
    w.plot(ax=ax, color=LAND, ec="white", lw=0.35)
    if GLOBAL.exists():
        g = pd.read_csv(GLOBAL)
        if {"lon_bin", "lat_bin", "n"} <= set(g.columns):
            # Sobre imagen satelital el morado se pierde: borde blanco y color mas claro.
            ax.scatter(g.lon_bin, g.lat_bin, s=3 + 12 * (g.n / g.n.max()) ** 0.5,
                       color=ESCALA["Global"], alpha=0.75, lw=0, zorder=3)
            n = int(g.n.sum())
        else:
            ax.scatter(g.lon, g.lat, s=2.2, color=ESCALA["Global"], alpha=0.55, lw=0, zorder=3)
            n = len(g)
        nota = f"sPlotOpen · {n:,} plots".replace(",", " ")
    else:
        nota = "sPlotOpen · coordinates pending"
    ax.add_patch(Rectangle((CHILE[0], CHILE[2]), CHILE[1] - CHILE[0], CHILE[3] - CHILE[2],
                           fc="none", ec=INK, lw=1.2, zorder=5))
    ax.set_xlim(-180, 180); ax.set_ylim(-58, 84)
    ax.annotate(nota, xy=(0.012, 0.045), xycoords="axes fraction", fontsize=8.4,
                color=ESCALA["Global"], fontweight="bold")
    desnudo(ax)
    titulo(ax, "a", "Global extent")


def panel_chile(ax, w) -> None:
    if not basemap(ax, CHILE):
        w.plot(ax=ax, color=LAND, ec="white", lw=0.4)
    p = pd.read_parquet(ROOT / "data" / "derived" / "plots_unified.parquet")
    # Encajadas y no a todo el ancho: como bandas completas, la Regional aparece partida en
    # dos --arriba y abajo de la Local-- y se lee como dos regiones en vez de una que contiene
    # a la otra. El encaje horizontal hace visible el anidamiento.
    ancho = CHILE[1] - CHILE[0]
    for i, (nombre, (lo, hi)) in enumerate(VENTANAS.items()):
        x0 = CHILE[0] + i * 0.055 * ancho
        w_i = ancho - 2 * i * 0.055 * ancho
        ax.add_patch(Rectangle((x0, lo), w_i, hi - lo, fc=PALE[nombre], alpha=0.30,
                               ec=ESCALA[nombre], lw=1.8, zorder=2 + i))
        # Blanco con halo: sobre imagen satelital el color de la escala no tiene contraste.
        ax.annotate(nombre, xy=(x0 + 0.25, hi - 0.5), ha="left", va="top", fontsize=8.6,
                    color="white", fontweight="bold", zorder=7,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground=ESCALA[nombre])])
    ax.scatter(p.lon, p.lat, s=2.4, color="#FFE14D", alpha=0.9, lw=0.2, ec="#7A5C00",
               zorder=6)
    ax.set_xlim(*CHILE[:2]); ax.set_ylim(*CHILE[2:])
    ax.annotate(f"Chile · {len(p):,} plots".replace(",", " "), xy=(0.05, 0.03), xycoords="axes fraction",
                fontsize=8.4, color="white", fontweight="bold")
    desnudo(ax)
    titulo(ax, "b", "Three nested windows")


def desnudo(ax) -> None:
    ax.set_facecolor(SEA); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(HAIR); s.set_linewidth(0.9)


# ---------------------------------------------------------------- panel del analisis
ICONOS = ROOT / "figures" / "iconos"


def icono(ax, nombre: str, x: float, y: float, alto: float = 0.082) -> bool:
    """Inserta `figures/iconos/<nombre>.svg` como TRAZO, no como imagen.

    Matplotlib no lee SVG, y exportarlo a PNG meteria un raster en una figura vectorial --- al
    ampliar el PDF se nota. `biodiv.svgicon` traduce el SVG a trazos de matplotlib, asi que el
    icono queda con resolucion infinita. Devuelve False si el archivo falta o usa algo fuera
    del subconjunto soportado, y entonces la figura sale igual sin el."""
    return svgicon.dibujar(ax, ICONOS / f"{nombre}.svg", x, y, alto)


def mini_dispersión(ax, x, y, w, h, color) -> None:
    r = np.random.default_rng(3)
    xs = x + w * (0.12 + 0.76 * r.random(26))
    ys = y + h * (0.12 + 0.76 * (r.random(26) * 0.45 + (xs - x) / w * 0.5))
    ax.plot(xs, ys, "o", ms=1.7, color=color, alpha=0.75, zorder=5)


def mini_bloques(ax, x, y, w, h) -> None:
    for i in range(4):
        for j in range(3):
            ax.add_patch(Rectangle((x + i * w / 4, y + j * h / 3), w / 4 * 0.88, h / 3 * 0.85,
                                   fc=PALE["National"] if (i + j) % 2 else "white",
                                   ec=HAIR, lw=0.5, zorder=5))


def mini_buffer(ax, x, y, w, h) -> None:
    cx, cy = x + w / 2, y + h / 2
    r = np.random.default_rng(1)
    pts = np.c_[x + w * r.random(22), y + h * r.random(22)]
    d = np.hypot((pts[:, 0] - cx) / w, (pts[:, 1] - cy) / h)
    ax.plot(pts[d > 0.26, 0], pts[d > 0.26, 1], "o", ms=1.7, color=SLATE, alpha=0.6, zorder=5)
    ax.add_patch(plt.Circle((cx, cy), 0.26 * w, fc="white", ec=ESCALA["Local"], lw=1.0,
                            zorder=6))
    ax.plot([cx], [cy], "o", ms=3, color=ESCALA["Local"], zorder=7)


def panel_analisis(ax) -> None:
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    titulo(ax, "c", "One comparison, repeated at every extent")

    caja(ax, 0.01, 0.62, 0.21, 0.26, fc="white")
    ax.text(0.115, 0.845, "Design", ha="center", fontsize=9, fontweight="bold", color=INK)
    ax.text(0.115, 0.795, "reflectance + climate\n+ topography", ha="center", va="top",
            fontsize=7.6, color=INK, linespacing=1.35)
    if not icono(ax, "satelite", 0.115, 0.672):
        mini_dispersión(ax, 0.035, 0.645, 0.16, 0.085, ESCALA["National"])

    for i, (nom, sub, col) in enumerate([("Location", "lon, lat, elevation", INK),
                                         ("Climate", "climate + topography", ESCALA["Local"])]):
        y = 0.33 - i * 0.30
        caja(ax, 0.01, y, 0.21, 0.24, color=col)
        ax.text(0.115, y + 0.185, nom, ha="center", fontsize=9, fontweight="bold", color=col)
        ax.text(0.115, y + 0.135, sub, ha="center", va="top", fontsize=7.8, color=INK)
        if not icono(ax, "ubicacion" if i == 0 else "clima", 0.115, y + 0.055):
            mini_dispersión(ax, 0.035, y + 0.025, 0.16, 0.075, col)
    ax.text(0.115, 0.585, "measured against", ha="center", fontsize=7.6, color=SLATE,
            style="italic")

    caja(ax, 0.30, 0.34, 0.17, 0.30, fc="white", color="#C0392B")
    ax.text(0.385, 0.595, "Margin", ha="center", fontsize=9.5, fontweight="bold",
            color="#C0392B")
    ax.text(0.385, 0.545, "difference in\nout-of-fold $R^2$", ha="center", va="top",
            fontsize=7.8, color=INK, linespacing=1.4)
    if not icono(ax, "margen", 0.385, 0.405):
        mini_bloques(ax, 0.315, 0.365, 0.14, 0.10)
    for y in (0.75, 0.45, 0.15):
        flecha(ax, (0.225, y), (0.30, 0.49))

    ax.plot([0.52, 0.52], [0.08, 0.92], "-", color=HAIR, lw=1.0)
    ax.text(0.545, 0.90, "Reported at four extents", fontsize=8.6, fontweight="bold",
            color=INK)
    for i, nombre in enumerate(ESCALA):
        y = 0.70 - i * 0.185
        caja(ax, 0.565, y, 0.40, 0.145, color=ESCALA[nombre], fc="white")
        ax.add_patch(Rectangle((0.565, y), 0.012, 0.145, fc=ESCALA[nombre], ec="none",
                               zorder=4))
        ax.text(0.593, y + 0.10, nombre, fontsize=8.6, fontweight="bold", color=ESCALA[nombre])
        ax.text(0.593, y + 0.055, {"Global": "13 389 plots · 180°",
                                   "National": "3,102 plots · 24.3°",
                                   "Regional": "1,246 plots · 8.0°",
                                   "Local": "488 plots · 2.0°"}[nombre],
                fontsize=7.6, color=INK)
        # caricatura del resultado: dos barras, una por linea base. Esquematica a proposito.
        bx = 0.82
        for k, (lab, frac) in enumerate((("loc.", 0.75), ("clim.", 0.45))):
            ax.add_patch(Rectangle((bx, y + 0.028 + k * 0.058), 0.115 * frac, 0.040,
                                   fc=PALE[nombre], ec=ESCALA[nombre], lw=0.8, zorder=5))
            ax.text(bx - 0.006, y + 0.048 + k * 0.058, lab, ha="right", va="center",
                    fontsize=6.6, color=SLATE)
        flecha(ax, (0.47, 0.49), (0.565, y + 0.072), color=HAIR, lw=0.9)


def main() -> None:
    w = gpd.read_file(MUNDO)
    fig = plt.figure(figsize=(13.2, 7.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1.08], width_ratios=[1.95, 1],
                  hspace=0.16, wspace=0.08)
    fig.canvas.draw()      # fija los transform antes de medir el grosor de los iconos
    panel_mundo(fig.add_subplot(gs[0, 0]), w)
    panel_chile(fig.add_subplot(gs[:, 1]), w)
    panel_analisis(fig.add_subplot(gs[1, 0]))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig00c_nature.{ext}", dpi=DPI, bbox_inches="tight")
    print(f"-> {FIG}/fig00c_nature.pdf"
          + ("" if GLOBAL.exists() else "   (panel a sin parcelas globales)"))


if __name__ == "__main__":
    main()
