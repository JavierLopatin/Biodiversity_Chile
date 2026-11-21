#!/usr/bin/env python3
"""Variante de la figura 3: los dos modelos en un solo panel, faceta por faceta.

Misma pregunta y mismos numeros que `scripts/115`, otra puesta en pagina. Alla los dos modelos
viven en paneles separados y el lector compara saltando la vista entre ejes; aqui comparten la
fila, asi que la comparacion es local -- se lee de un vistazo cuanto de la ganancia aparece solo
al sumar clima.

El modelo nulo geografico deja de ser un punto y pasa a ser una MARCA VERTICAL que cruza la
fila entera: con dos modelos por faceta el circulo blanco competia con ellos por la atencion,
y lo que el nulo tiene que hacer es ser la referencia, no un tercer dato.

    marca vertical    modelo nulo geografico (lon, lat, elevacion)
    circulo lleno     reflectancia sola
    triangulo lleno   reflectancia + clima

El color dice si ese modelo le gana al nulo, y es distinto para cada uno -- azul la
reflectancia, naranjo el clima-- porque la pregunta del paper no es cuantas facetas ganan sino
CUAL de los dos modelos las gana. Gris cuando pierde, para los dos.

Aqui "gana" es solo el signo del margen, a diferencia de `scripts/115`, que ademas exige R2
absoluto positivo. Ese segundo criterio existe porque cuando el nulo es negativo superarlo solo
dice "menos malo que la geografia", y el modelo sigue sin predecir (TD q1/q2 y PD q2 sin clima).
Pero codificarlo en el color producia mancuernas grises que se extienden a la DERECHA del nulo,
que es exactamente lo que la leyenda llama ganancia: una regla escondida contradiciendo a la
leyenda. Aqui las dos cosas se leen por separado y ninguna va en el color: el margen lo dice la
geometria de la mancuerna, y la falta de capacidad predictiva la dice la LINEA PUNTEADA EN
CERO -- TD q1/q2 y PD q2 caen enteras a su izquierda. El pie de figura tiene que decirlo, porque
la linea sola no lo explica.

Los asteriscos salen de `scripts/118`: bootstrap por bloques de 20 km sobre la diferencia de
errores cuadraticos contra el nulo, con Benjamini-Hochberg sobre las 52 pruebas. No es un
F-test ni un t-test -- ninguno de los dos aplica a un R2 fuera de muestra de un bosque
aleatorio con residuos espacialmente autocorrelacionados; el detalle esta en `scripts/118`.

EL PANEL b (agregado 2026-10-14) resume lo mismo a las cuatro extensiones. Tiene una trampa
que el pie de figura tiene que desarmar: sus R2 son AGRUPADOS y los del panel a estan centrados
dentro de bandas de 2 grados, asi que los niveles no se pueden comparar entre paneles. No es un
detalle: a extension nacional la riqueza cruda da +0,154 centrada dentro de banda y NEGATIVO
agrupada. La razon es la que sostiene el paper --agrupado, el gradiente latitudinal esta dentro
del R2 y la ubicacion lo predice casi entero-- y centrar no es una opcion en la ventana local,
donde hay una sola banda de 2 grados. Lo que el panel b dice es la TENDENCIA, no el nivel: al
acortar la ventana, la linea base pierde su gradiente y la reflectancia sola la alcanza.

Uso:
    python scripts/117_figure_fig03_variante.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables" / "margen_sin_clima.csv"
SIG = ROOT / "results" / "tables" / "significancia_margen.csv"
#: para el panel b: las tres ventanas anidadas y el peldaño global
ESC = ROOT / "results" / "tables" / "escalas_anidadas.csv"
ESC_REFL = ROOT / "results" / "tables" / "escalas_anidadas_reflectancia.csv"
GLOB = ROOT / "results" / "tables" / "global_coords_elev.csv"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biodiv import figures as fg              # noqa: E402
from biodiv import facetas_paper as FP          # noqa: E402

# Panel a: dos disenos a extension nacional, separados por luminosidad del color nacional.
# Panel b: cuatro extensiones, cada una con su color y su marcador del registro.
BLUE, ORANGE = fg.shades("national", 2)
GREY, DARK = fg.NEUTRAL["grid"], fg.NEUTRAL["zero"]
DPI = 300
# El estilo y la codificacion visual vienen del registro de `biodiv.figures`, no de
# constantes locales: cada script tenia sus propios hex y su propio cuerpo de letra, y
# derivaban. Nature Communications pide Arial/Helvetica y 5--8 pt al tamano de impresion.
fg.set_paper_style()

#: (columna de R2 absoluto, columna de margen, marcador, color de ganancia, desplazamiento en y)
#: El desplazamiento separa las dos mancuernas dentro de la fila; sin el se pisan y la figura
#: deja de poder leerse justo donde los dos modelos difieren poco, que es la mitad de los casos.
MODELOS = [
    ("R2_gm", "gm", "o", BLUE, -0.20),
    ("R2_gm_clima", "gm_clima", "^", ORANGE, +0.20),
]

FAMILIAS = FP.FAMILIAS
ORDEN = FP.ORDEN
HUECO = 1.2          #: mas hueco que en `scripts/115`: cada fila ocupa ahora dos mancuernas

LAB = FP.LAB

def posiciones() -> tuple[dict, list]:
    y, sep, cur = {}, [], 0.0
    for k, (_, fs) in enumerate(FAMILIAS):
        if k:
            sep.append(cur - HUECO / 2)
            cur += HUECO
        for fa in fs:
            y[fa] = cur
            cur += 1.0
    return y, sep

def panel_escalas(ax) -> None:
    """Margen medio de los dos disenos sobre la ubicacion, a las cuatro extensiones."""
    e = pd.read_csv(ESC); r = pd.read_csv(ESC_REFL)
    k = ["faceta", "ventana", "draw"]
    m = e.merge(r[k + ["margen", "R2_nulo"]], on=k, suffixes=("", "_refl"))
    m = m[m.faceta.isin(FP.ORDEN)]
    assert len(m), "sin facetas comunes entre las dos corridas de escalas"
    # Las dos corridas tienen que compartir parcelas y pliegues: si no, las dos series del
    # panel se restan contra lineas base distintas y la comparacion es falsa. Se verifica por
    # el R2 del nulo, que es el mismo modelo sobre los mismos datos en las dos.
    dif = (m.R2_nulo - m.R2_nulo_refl).abs().max()
    assert dif < 1e-9, (f"la linea base difiere entre corridas (max {dif:.3f}): las dos "
                        "corridas no comparten parcelas")
    g = m.groupby("ventana")[["margen_refl", "margen"]].mean()
    orden = ["nacional", "regional", "local"]
    gl = pd.read_csv(GLOB)
    gl = gl[(gl.km == 20) & (gl.nulo == "coords_elev")].groupby("modelo").margen.mean()

    # El eje x es la extension: cada punto lleva el color y el marcador de la suya, y los dos
    # DISENOS se separan por el trazo. Misma regla que el panel c de la Fig. 6.
    EXT = ["global", "national", "regional", "local"]
    handles = []
    for col, glm, dash, lab in (("margen_refl", "landsat", (0, (1, 1.6)),
                                 "reflectance alone"),
                                ("margen", "amb+lsat", "-", "reflectance + climate")):
        y = [gl[glm]] + [g.loc[v, col] for v in orden]
        handles.append(fg.ladder(ax, y, EXT, dash=dash, label=lab))
    # la linea separa el inventario independiente de las tres ventanas del mismo
    ax.axvline(0.5, color=GREY, lw=0.9, ls=(0, (3, 2)))
    ax.axhline(0, color=DARK, lw=1.0, ls=(0, (4, 3)))
    ax.set_xticks(range(4))
    ax.set_xticklabels(["180°\n(sPlotOpen)", "24.3°", "8.0°", "2.0°"])
    ax.get_xticklabels()[0].set_fontsize(8)
    ax.set_xlim(-0.45, 3.35)
    ax.set_xlabel("latitudinal extent")
    ax.set_ylabel("mean margin over location\n(pooled $R^2$)")
    ax.set_title("b", loc="left", fontweight="bold")
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    t = pd.read_csv(TAB)
    t = t[t.faceta.isin(ORDEN)].copy()
    t["R2_gm_clima"] = t.piso_coords + t.gm_clima
    t["orden"] = t.faceta.map({k: i for i, k in enumerate(ORDEN)})
    t = t.sort_values("orden").reset_index(drop=True)

    # asteriscos: q de Benjamini-Hochberg sobre el margen (`scripts/118`). Si la tabla no
    # existe la figura sale igual, sin asteriscos, en vez de reventar.
    try:
        sg = pd.read_csv(SIG).fillna({"sig": ""})
        est = {(r.faceta, r.modelo): str(r.sig) for _, r in sg.iterrows()}
        n_pruebas = int((sg.familia_prueba == "margen").sum())
    except FileNotFoundError:
        print("[aviso] falta significancia_margen.csv: figura sin asteriscos")
        est, n_pruebas = {}, 0

    Y, SEP = posiciones()
    fig = plt.figure(figsize=(9.2, 11.6))
    # hspace holgado: con 0,14 el rotulo del eje x del panel a chocaba con el titulo del b
    gs = fig.add_gridspec(2, 1, height_ratios=[9.6, 2.9], hspace=0.26)
    ax = fig.add_subplot(gs[0])

    for _, r in t.iterrows():
        i = Y[r.faceta]
        # la marca del nulo cruza la fila entera, por detras de las dos mancuernas
        ax.plot([r.piso_coords] * 2, [i - 0.42, i + 0.42], color=DARK, lw=1.7, zorder=3,
                solid_capstyle="butt")
        for col, mar, mk, c_win, dy in MODELOS:
            gana = bool(r[mar] > 0)
            c = c_win if gana else GREY
            ax.plot([r.piso_coords, r[col]], [i + dy] * 2, color=c,
                    lw=2.6 if gana else 1.5, alpha=1.0 if gana else 0.55, zorder=2,
                    solid_capstyle="round")
            ax.plot(r[col], i + dy, mk, ms=7 if gana else 5.5, color=c,
                    mec="white", mew=0.8, zorder=4)
            if gana:
                ax.text(max(r[col], r.piso_coords) + 0.018, i + dy,
                        f"+{r[mar]:.3f}{est.get((r.faceta, mar), '')}",
                        va="center", fontsize=8, color=c, fontweight="bold")

    for sy in SEP:
        ax.axhline(sy, color=fg.NEUTRAL["hair"], lw=0.8, zorder=1)
    # punteada y no solida: marca el limite de la capacidad predictiva (a su izquierda el
    # modelo no explica nada), no un valor mas de la grilla
    ax.axvline(0, color=DARK, lw=1.0, ls=(0, (4, 3)), zorder=1)

    ax.set_yticks([Y[k] for k in t.faceta])
    ax.set_yticklabels([LAB.get(k, k) for k in t.faceta])
    ax.set_xlabel("out-of-fold $R^2$, centred within 2° latitude bins")
    ax.grid(axis="x", lw=0.4, color=fg.NEUTRAL["hair"], zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.13, 0.82)
    ax.invert_yaxis()
    ax.set_ylim(max(Y.values()) + 0.8, -1.2)

    for nombre, fs in FAMILIAS:
        ax.text(-0.122, Y[fs[0]] - 0.75, nombre.upper(), fontsize=8, style="italic",
                color=fg.NEUTRAL["grid"], va="center", ha="left", zorder=5)

    h = [Line2D([], [], ls="-", lw=1.7, color=DARK,
                label="location baseline (longitude, latitude, elevation)"),
         Line2D([], [], marker="o", ls="-", ms=6.5, lw=2.4, color=BLUE,
                label="reflectance alone — gain"),
         Line2D([], [], marker="^", ls="-", ms=6.5, lw=2.4, color=ORANGE,
                label="reflectance + climate — gain"),
         Line2D([], [], marker="s", ls="-", ms=5.5, lw=1.5, color=GREY, alpha=0.55,
                label="loss over the baseline")]
    # arriba a la derecha pero una fila mas abajo: abajo tapaba las tres ultimas filas de
    # Isomap y pegada al techo tapaba el margen de la riqueza cruda, la fila mas larga de la
    # figura. A la altura de las TD el lado derecho esta vacio.
    ax.legend(handles=h, fontsize=8.5, loc="upper right", bbox_to_anchor=(0.998, 0.935),
              framealpha=0.95, handletextpad=0.6, borderpad=0.6, labelspacing=0.45)

    ax.set_title("a", loc="left", fontweight="bold")
    panel_escalas(fig.add_subplot(gs[1]))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig03alt_remote_vs_geography.{ext}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {FIG / 'fig03alt_remote_vs_geography'}.{{png,pdf}}")
    for col, mar, _, _, _ in MODELOS:
        g = (t[mar] > 0) & (t[col] > 0)
        print(f"{col:14s} gana en {int(g.sum()):2d} de {len(t)}")

if __name__ == "__main__":
    main()
