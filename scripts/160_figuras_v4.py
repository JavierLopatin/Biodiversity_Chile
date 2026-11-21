#!/usr/bin/env python3
"""Las seis figuras del esqueleto v4.

v4 reordena la jerarquia del manuscrito: el hallazgo es que el numero publicado como
``habilidad del satelite'' es una propiedad de la geometria del muestreo y de la linea base, y
la separacion composicion/cantidad pasa a ser un resultado y no el titular. Ese hilo necesita
dos figuras que v3 no tiene --- la funcion del optimismo (fig. 2) y los tres nulos (fig. 4) ---
y reencuadra cuatro que si tiene.

    fig_v4_01_diseno       extension contra espaciamiento: las dos no estan correlacionadas
    fig_v4_02_optimismo    LA figura: optimismo contra clase de vecino, los dos datasets
    fig_v4_03_disociacion  el puntaje sigue al protocolo y el margen no
    fig_v4_04_nulos        las mismas respuestas medidas contra tres lineas base
    fig_v4_05_facetas      margen por variable de respuesta, los dos datasets
    fig_v4_06_aleatoria    bajo folds aleatorios, en muestreo denso, el margen no existe

Reglas de codificacion que se respetan (registro de `src/biodiv/figures.py`): el color y la
forma dicen la extension, el panel dice contra que se compara, el relleno dice si es nuestro
pool o la replica independiente. Las familias de facetas no llevan color.

Uso:
    python scripts/160_figuras_v4.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from biodiv import facetas_paper as FP  # noqa: E402
from biodiv import figures as fg  # noqa: E402

TABLAS = RAIZ / "results" / "tables"
FIGS = RAIZ / "results" / "figures"

DENSIDAD = ["<0.5", "0.5-1", "1-2", "2-5", ">5"]
# Rotulo del eje: la clase es un intervalo de distancia al vecino, no un numero. El separador
# decimal es el punto desde 2026-10-20, igual que el manuscrito; estas cadenas eran las ultimas
# comas decimales del repertorio grafico y no se veian con un grep de `{,}` porque son
# literales y no un formato.
DENS_ROT = ["<0.5", "0.5–1", "1–2", "2–5", ">5"]

#: El piso de varianza predeclarado (sd dentro de clase < 0,30 de la global) suprime una celda
#: de 80 en Chile: el segundo eje Isomap en la clase densa, con razon 0,17. Esa celda da un
#: optimismo de 1,255, cuatro veces el siguiente valor, justamente porque el denominador del
#: $R^2$ casi se anula --- que es el modo de fallo que el piso existe para atrapar. La figura
#: aplica el mismo piso que Metodos, y por eso la curva chilena va sobre 15 respuestas y no 16,
#: igual que `optimismo_densidad_test.csv`. Dibujarla con las 16 mostraria el artefacto como si
#: fuera senal.
PISO_SUPRIME = {"isomap2_pa_unified"}

# Nombres legibles. Las dos listas no se solapan: Chile y el global usan sets distintos, y eso
# es parte del resultado --- por eso la figura 5 va en dos paneles y no en uno compartido.
ROTULO = {
    "hill_q0_unified": "Richness (raw)", "hill_q0": "Richness",
    "hill_q1": "Shannon", "hill_q1_unified": "Shannon",
    "td_inext_q0": "Richness, cov.-std.", "td_inext_q1": "Shannon, cov.-std.",
    "td_inext_q2": "Simpson, cov.-std.",
    "pd_inext_q0": "PD, cov.-std.", "pd_inext_q1": r"PD $q_1$, cov.-std.",
    "pd_inext_q2": r"PD $q_2$, cov.-std.",
    "mpd_unified": "MPD", "mntd_unified": "MNTD", "ses_pd_unified": "SES PD",
    "mpd_abund": "MPD", "mntd_abund": "MNTD",
    "isomap1_pa_unified": "Composition 1", "isomap2_pa_unified": "Composition 2",
    "isomap3_pa_unified": "Composition 3",
    "lcbd_pa_unified": "Uniqueness (p/a)", "lcbd_freq_unified": "Uniqueness (freq.)",
    "lcbd_count_sorensen": "Uniqueness (counts)", "lcbd_ecoregion": "Uniqueness (ecoregion)",
    "gdum_uniqueness": "Uniqueness (GDUM)",
    "fd_dis": "Functional dispersion", "fd_div": "Functional divergence",
    "fd_eve": "Functional evenness",
}


#: Rotulo corto de cada familia para las bandas de las figuras 4 y 5. El largo de
#: `FP.FAMILIAS` no cabe al costado de un eje de 16 filas.
CORTO = {"Taxonomic richness": "Taxonomic", "Phylogenetic": "Phylogenetic",
         "Compositional uniqueness": "Uniqueness",
         "Floristic composition (ordination)": "Composition"}

#: Las familias del lado global. No estan en `src/biodiv/facetas_paper.py` porque ese modulo
#: define las facetas del paper chileno. Dos diferencias son del DATO y no de una decision de
#: figura: el global lleva una familia funcional que Chile no puede calcular --- no hay matriz
#: de rasgos --- y no lleva composicion, porque la matriz de disimilitud de 50.000 sitios no
#: cabe en memoria (Biodiversity_Global/docs/02_facetas.md). Verlas vacias a cada lado es
#: informacion, no un hueco de la figura.
FAMILIAS_GLOBAL = [
    ("Taxonomic", ["hill_q0", "hill_q1"]),
    ("Phylogenetic", ["mpd_abund", "mntd_abund"]),
    ("Functional", ["fd_dis", "fd_eve", "fd_div"]),
    ("Uniqueness", ["gdum_uniqueness", "lcbd_ecoregion"]),
]


def por_familia(v: pd.Series, familias=None) -> tuple[list[str], list[tuple[str, int, int]]]:
    """Orden de respuestas agrupado por familia, y los limites de cada banda.

    Dentro de cada familia se ordena por el valor, asi que el ranking sigue legible; lo que se
    pierde es el ranking GLOBAL, y se pierde a proposito: la afirmacion del paper es por
    familia --- la cantidad no sobrevive al clima y la composicion si --- y con las familias
    entreveradas el lector tiene que reconstruirla desde los rotulos.
    """
    familias = familias or [(CORTO[n], fs) for n, fs in FP.FAMILIAS]
    orden, bandas = [], []
    # Al reves, porque el eje y crece hacia ARRIBA: asi la primera familia del paper queda
    # arriba del panel y el orden de lectura es el del texto.
    for nom, fs in reversed(familias):
        hay = v.reindex([f for f in fs if f in v.index]).sort_values().index.tolist()
        if not hay:
            continue
        bandas.append((nom, len(orden), len(orden) + len(hay)))
        orden += hay
    return orden, bandas


def banda(ax, bandas, *, x=None) -> None:
    """Las franjas que separan familias. Tinta neutra: el registro no le da color a la familia."""
    for k, (nom, i0, i1) in enumerate(bandas):
        if k % 2 == 0:
            ax.axhspan(i0 - 0.5, i1 - 0.5, color=fg.NEUTRAL["hair"], alpha=0.45, lw=0,
                       zorder=0)
        if x is not None:
            ax.text(x, (i0 + i1 - 1) / 2, nom, ha="right", va="center", fontsize=5.8,
                    color=fg.NEUTRAL["grid"], zorder=5)


def rot(f: str) -> str:
    return ROTULO.get(f, f.replace("_", " "))


def cero(ax, horizontal: bool = True) -> None:
    """La linea del cero, que es la referencia de todo margen."""
    f = ax.axhline if horizontal else ax.axvline
    f(0, color=fg.NEUTRAL["zero"], lw=0.7, zorder=0)


def margenes_nacionales() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Los tres margenes nacionales, los TRES sobre el pool unificado y los TRES medidos.

    Dos salen de `significancia_margen.csv`, que mide contra el nulo geografico: `gm` es la
    reflectancia y `gm_clima` la reflectancia con clima.

    El tercero --- lo que la reflectancia agrega SOBRE el clima --- sale de
    `significancia_incremento_clima.csv`, que es la misma corrida de `scripts/118` con
    `--nulo clima`: los mismos disenos, el mismo pool, los mismos bloques, y cada margen con
    su bootstrap por bloques y su correccion BH. Las dos aserciones de abajo lo verifican
    columna a columna contra la otra tabla.

    ESTO ERA UN DEFECTO. El primer borrador derivaba esa cantidad restando los $R^2$ de
    `gm_clima` y `clima`, porque la tabla medida no se habia encontrado. La resta da el mismo
    numero hasta el cuarto decimal --- son los mismos ajustes --- pero no trae intervalo, asi
    que la figura declaraba "no interval for this contrast" y el panel b de la Fig. 4 no podia
    poner asteriscos. Con la tabla medida la cantidad del medio es significativa en 7 de 16
    respuestas, que es informacion que el manuscrito estaba tirando.

    POR QUE NO `escalas_anidadas_clima.csv`, que es lo que usaba el borrador anterior: esa
    tabla es Living Trees SOLA submuestreada a 400 parcelas (227 en algunas facetas), no el
    pool unificado de hasta 3.102. Daba +0,0175 contra el +0,0332 de aqui --- casi el doble ---
    y volvia literalmente falso el titulo de R3, que afirma que las tres cantidades se miden
    sobre las MISMAS parcelas.
    """
    t = pd.read_csv(TABLAS / "significancia_margen.csv")
    gm = t[(t.familia_prueba == "margen") & (t.modelo == "gm")].set_index("faceta")
    gc = t[(t.familia_prueba == "margen") & (t.modelo == "gm_clima")].set_index("faceta")
    cl = t[(t.familia_prueba == "representacion") & (t.modelo == "clima")].set_index("faceta")
    ic = pd.read_csv(TABLAS / "significancia_incremento_clima.csv")
    ec = ic[ic.modelo == "gm_clima"].set_index("faceta")
    comun = ec.index.intersection(cl.index)
    assert np.allclose(ec.R2_nulo.reindex(comun), cl.R2.reindex(comun)), \
        "el nulo del incremento no es el diseno de clima; no seria el margen sobre clima"
    assert np.allclose(ec.R2.reindex(comun), gc.R2.reindex(comun)), \
        "el modelo del incremento no es gm_clima; las dos tablas no son la misma corrida"
    return gm, gc, ec, cl


def margenes_globales() -> dict:
    """Las TRES mismas comparaciones en sPlotOpen, a 20 km, con el nulo pareado.

    El nulo importa mas que cualquier otra decision de esta figura. `global_rf_sweep.csv` mide
    contra `coords`, que es lon y lat pelados, mientras que la linea base del paper chileno es
    lon, lat y ELEVACION. Contra `coords` el margen global de reflectancia mas clima es
    $+0,108$; contra el nulo pareado es $+0,072$, contra el $+0,063$ chileno. La diferencia
    entre los dos nulos globales es mayor que la diferencia entre los dos datasets, asi que
    usar el equivocado convertiria una replica en una discrepancia.

    `global_coords_elev.csv` tiene el nulo pareado para los nueve facetas en `amb+lsat`, pero
    para `landsat` solo trae la fila agregada `MEDIA_9`: una MEDIA de nueve, no una mediana, y
    sin tabla por respuesta. Va a la figura marcada como tal y sin conteo de significancia,
    porque inventarle uno seria inventar la prueba.
    """
    g = pd.read_csv(TABLAS / "global_rf_sweep.csv")
    ce = pd.read_csv(TABLAS / "global_coords_elev.csv")
    am = g[(g.km == 20) & (g.modelo == "amb+lsat") & (g.nulo == "ambiental")]
    gc = ce[(ce.km == 20) & (ce.modelo == "amb+lsat")]
    ls = ce[(ce.km == 20) & (ce.modelo == "landsat")]
    assert len(am) == 9 and len(gc) == 9, (len(am), len(gc))
    assert list(ls.faceta) == ["MEDIA_9"], list(ls.faceta)
    return dict(sola=float(ls.margen.iloc[0]), sobre_clima=float(am.margen.median()),
                con_clima=float(gc.margen.median()), sig_clima=int((am.q < 0.05).sum()),
                pos_con_clima=int((gc.margen > 0).sum()), n=9)


# =====================================================================================
def fig01_diseno() -> Path:
    """Extension contra espaciamiento. El punto: las dos no estan correlacionadas.

    Es la figura de diseno de v4 y reemplaza al mapa de cuatro extensiones de v3. El mapa
    mostraba DONDE estan las parcelas; esta muestra la propiedad del muestreo de la que
    depende todo el resto, y deja ver de una que la red mas compacta es tambien la mas
    agrupada --- el confundido que el paper tiene que declarar y no puede resolver con n = 2
    inventarios.
    """
    g = pd.read_csv(TABLAS / "geometria_muestreo.csv").set_index("red")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.9))

    orden = ["parcelas_cl", "living_trees", "ambos", "splotopen_replica"]
    ext = {"parcelas_cl": "local", "living_trees": "national", "ambos": "national",
           "splotopen_replica": "global"}
    etiq = {"parcelas_cl": "Parcelas-CL", "living_trees": "Living Trees",
            "ambos": "pooled", "splotopen_replica": "sPlotOpen"}
    dx = {"parcelas_cl": (9, -3), "living_trees": (9, 0), "ambos": (9, -14),
          "splotopen_replica": (-52, 2)}

    for r in orden:
        f = g.loc[r]
        # El pool comparte extension con Living Trees, asi que comparte color; lo separa el
        # relleno hueco, que en el registro significa "no es una red, es la union de dos".
        kw = fg.style(ext[r])
        if r == "ambos":
            kw.update(markerfacecolor="white", markeredgewidth=1.4)
        a.plot(f.grados_latitud, f.vmc_mediana_km, **kw)
        a.annotate(f"{etiq[r]}\n$n={int(f.n):,}$".replace(",", "\\,"),
                   (f.grados_latitud, f.vmc_mediana_km), textcoords="offset points",
                   xytext=dx[r], fontsize=6.8, color=fg.EXTENT[ext[r]]["color"])
    a.set_yscale("log")
    a.set_xlabel("Latitudinal extent (degrees)")
    a.set_ylabel("Median nearest-neighbor\ndistance (km)")
    a.set_xlim(0, 145)
    a.grid(alpha=0.25, lw=0.4)
    fg.panel(a, "a")

    # Panel b: la fraccion de parcelas con un vecino muy cerca, que es lo que la mediana
    # esconde. Parcelas-CL tiene 76 % de parcelas con un vecino a menos de 500 m.
    y = np.arange(len(orden))
    b.barh(y + 0.19, [g.loc[r].frac_vmc_bajo_1km for r in orden], height=0.34,
           color=[fg.EXTENT[ext[r]]["color"] for r in orden], alpha=0.45,
           edgecolor="none")
    b.barh(y - 0.19, [g.loc[r].frac_vmc_bajo_05km for r in orden], height=0.34,
           color=[fg.EXTENT[ext[r]]["color"] for r in orden], alpha=0.95,
           edgecolor="none")
    # Los parches de la leyenda van en tinta neutra: el color de la barra ya codifica la
    # extension, asi que reutilizarlo para el umbral pondria dos significados en un canal.
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(facecolor=fg.NEUTRAL["grid"], alpha=0.45, label="< 1 km"),
                      Patch(facecolor=fg.NEUTRAL["grid"], alpha=0.95, label="< 500 m")],
             loc="lower right", fontsize=6.5)
    b.set_yticks(y, [etiq[r] for r in orden], fontsize=7)
    b.invert_yaxis()
    b.set_xlabel("Fraction of plots with a neighbor closer than")
    b.set_xlim(0, 1)
    b.grid(axis="x", alpha=0.25, lw=0.4)
    fg.panel(b, "b")

    fig.tight_layout()
    return fg.save_figure(fig, "fig_v4_01_diseno", FIGS, also_png=True)


# =====================================================================================
def fig02_optimismo() -> Path:
    """La funcion del optimismo. Es el titular de v4 y no existia.

    Dos datasets independientes, 24 variables de respuesta entre los dos, en un solo eje. El
    eje x es la clase de distancia al vecino mas cercano, que cualquier estudio puede calcular
    sobre su propia red --- que es lo que vuelve el resultado un instrumento y no una queja.
    """
    ch = pd.read_csv(TABLAS / "optimismo_densidad.csv")
    ch["optimismo"] = ch.R2_diseno_aleatorio - ch.R2_diseno_bloques
    ch = ch[~ch.faceta.isin(PISO_SUPRIME)]
    gl = pd.read_csv(TABLAS / "densidad_global_facetas.csv")
    gl_o = gl[gl.cantidad == "optimismo"]
    agr = pd.read_csv(TABLAS / "densidad_global.csv")

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.0))
    x = np.arange(len(DENSIDAD))

    # Panel a: las curvas por faceta de los dos datasets, finas, mas la mediana gruesa.
    for faceta, d in ch.groupby("faceta"):
        m = d.groupby("estrato").optimismo.median().reindex(DENSIDAD)
        a.plot(x, m.values, color=fg.EXTENT["national"]["color"], lw=0.5, alpha=0.3)
    for faceta, d in gl_o.groupby("faceta"):
        m = d.set_index("densidad").valor.reindex(DENSIDAD)
        a.plot(x, m.values, color=fg.EXTENT["global"]["color"], lw=0.5, alpha=0.35)

    mch = ch.groupby("estrato").optimismo.median().reindex(DENSIDAD)
    mgl = gl_o.groupby("densidad").valor.median().reindex(DENSIDAD)
    a.plot(x, mch.values, **fg.style("national", line=True), lw=1.8,
           label=f"Chile, {ch.faceta.nunique()} responses")
    a.plot(x, mgl.values, **fg.style("global", line=True), lw=1.8,
           label=f"sPlotOpen, {gl_o.faceta.nunique()} responses")
    cero(a)
    a.set_xticks(x, DENS_ROT)
    a.set_xlabel("Distance to nearest plot (km)")
    a.set_ylabel("Optimism of the score\n($R^2$ random folds $-$ $R^2$ 20 km blocks)")
    a.annotate(r"$\rho = -0.90$, 15/15" "\n" r"$\rho = -1.00$, 9/9",
               (0.46, 0.60), xycoords="axes fraction", fontsize=6.5,
               color=fg.NEUTRAL["grid"])
    a.annotate("one Chilean response suppressed\nby the predeclared variance floor",
               (0.46, 0.40), xycoords="axes fraction", fontsize=6,
               color=fg.NEUTRAL["grid"])
    a.legend(loc="upper right", fontsize=6.5)
    a.grid(alpha=0.25, lw=0.4)
    fg.panel(a, "a")

    # Panel b: la misma funcion para cada conjunto de predictores, en LOS DOS datasets. El
    # punto es que la inflacion no es una propiedad de la reflectancia: las coordenadas solas
    # dan la curva mas alta y la reflectancia sola la mas baja, en Chile y en sPlotOpen.
    #
    # Codificacion, la del registro y no una inventada para este panel: el COLOR dice el
    # dataset --- verde nacional, rosa global, igual que el panel a, que es donde el lector lo
    # aprende --- y el RELLENO dice si es nuestro pool o la replica independiente. Lo unico
    # que queda libre es el MARCADOR, y ese dice el conjunto de predictores, reusando el
    # registro de lineas base donde se puede: `o` ubicacion, `s` clima, `^` reflectancia.
    #
    # Los cinco conjuntos NO son un gradiente de nada, asi que una rampa de luminosidad de un
    # solo tono --- que es lo que hacia `shades` --- dice una ordenacion que no existe.
    CONJ = [
        ("coords",      "coordinates only",              "o"),
        ("coords_elev", "coordinates + elevation",       "v"),
        ("ambiental",   "climate + topography",          "s"),
        ("amb+lsat",    "climate + topo. + reflectance", "D"),
        ("landsat",     "reflectance only",              "^"),
    ]
    o = agr[(agr.cantidad == "optimismo") & (agr.km == "20")]
    cc = pd.read_csv(TABLAS / "optimismo_conjuntos.csv")
    cc = cc[~cc.faceta.isin(PISO_SUPRIME)]
    for c, lab, mk in CONJ:
        for ext, v in [
            ("national", cc[cc.conjunto == c].groupby("estrato").optimismo.median()
                           .reindex(DENSIDAD)),
            ("global",   o[o.conjunto == c].set_index("densidad").valor.reindex(DENSIDAD)),
        ]:
            b.plot(x, v.values, **fg.style(ext, line=True, marker=mk, markersize=3.6,
                                           linewidth=1.0, alpha=0.9))
    cero(b)
    # La leyenda es solo de marcadores: el color ya lo explico el panel a, y repetirlo aqui
    # gastaria la mitad del eje en decir dos veces lo mismo.
    from matplotlib.lines import Line2D
    b.legend(handles=[Line2D([], [], color=fg.NEUTRAL["ink"], marker=mk, ms=3.6, lw=1.0,
                             label=lab) for _, lab, mk in CONJ],
             loc="upper right", fontsize=6.0, handlelength=1.8)
    b.annotate(r"$\rho \leq -0.90$ in all ten curves", (0.035, 0.055),
               xycoords="axes fraction", fontsize=6, color=fg.NEUTRAL["grid"])
    tabla_conjuntos(o, cc)
    b.set_xticks(x, DENS_ROT)
    b.set_xlabel("Distance to nearest plot (km)")
    b.set_ylabel("Optimism, by predictor set\n(both datasets)")
    b.grid(alpha=0.25, lw=0.4)
    fg.panel(b, "b")

    fig.tight_layout()
    return fg.save_figure(fig, "fig_v4_02_optimismo", FIGS, also_png=True)


# =====================================================================================
def tabla_conjuntos(o: pd.DataFrame, cc: pd.DataFrame) -> None:
    """Las medianas que dibuja el panel 2b, al disco, con los dos datasets en una sola tabla.

    Existe por la regla del repositorio: ningun numero del `.tex` se escribe a mano. El caption
    del panel cita el orden de los conjuntos a los dos lados, y sale de aqui y no de una
    lectura a ojo de la figura. Una sola derivacion para la figura y para el texto.
    """
    filas = []
    for c in ["coords", "coords_elev", "ambiental", "amb+lsat", "landsat"]:
        for nom, v in [
            ("Chile", cc[cc.conjunto == c].groupby("estrato").optimismo.median()
                        .reindex(DENSIDAD)),
            ("sPlotOpen", o[o.conjunto == c].set_index("densidad").valor.reindex(DENSIDAD)),
        ]:
            filas.append(dict(dataset=nom, conjunto=c,
                              **{f"opt_{k}": x for k, x in zip(DENSIDAD, v.values)}))
    t = pd.DataFrame(filas).round(4)
    t["procedencia"] = ("scripts/160_figuras_v4.py desde optimismo_conjuntos.csv (Chile, "
                        "scripts/163) y densidad_global.csv km=20; mediana entre respuestas")
    t.to_csv(TABLAS / "optimismo_por_conjunto.csv", index=False)


def fig03_disociacion() -> Path:
    """El puntaje sigue al protocolo y el margen no.

    Es la justificacion de la cantidad que el paper reporta, y hay que darla antes de
    reportarla. El panel b anade lo que v3 no muestra: que el nulo cae junto con el modelo,
    que es la razon MECANICA de que la diferencia se conserve.
    """
    g = pd.read_csv(TABLAS / "global_rf_sweep.csv")
    m = g[(g.modelo == "amb+lsat") & (g.nulo == "ambiental")]
    c = g[(g.modelo == "amb+lsat") & (g.nulo == "coords")]
    kms = sorted(m.km.unique())

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.0))

    r2 = m.groupby("km").R2_modelo.median().reindex(kms)
    mg = m.groupby("km").margen.median().reindex(kms)
    a.plot(kms, r2.values, color=fg.EXTENT["global"]["color"], marker="D", ms=4.6,
           markerfacecolor="white", markeredgewidth=1.4, lw=1.5,
           label=r"$R^2$ of the model")
    a.plot(kms, mg.values, color=fg.NEUTRAL["ink"], marker="s", ms=3.8, lw=1.5,
           ls=(0, (4, 2)), label="margin over climate")
    cero(a)
    a.set_xscale("log")
    a.set_xticks(kms, [str(k) for k in kms])
    a.set_xlabel("Spatial block size (km)")
    a.set_ylabel("Median across 9 responses")
    a.annotate(r"$\rho = -1.00$", (kms[2], r2.iloc[2]), textcoords="offset points",
               xytext=(4, 9), fontsize=7, color=fg.EXTENT["global"]["color"])
    a.annotate(r"$\rho = +0.20$, $p = 0.70$", (kms[2], mg.iloc[2]),
               textcoords="offset points", xytext=(4, -14), fontsize=7,
               color=fg.NEUTRAL["ink"])
    a.legend(loc="upper right", fontsize=6.5)
    a.grid(alpha=0.25, lw=0.4)
    fg.panel(a, "a")

    # Panel b: el modelo y los dos nulos juntos. Las tres curvas bajan; lo que no baja es la
    # distancia entre el modelo y el nulo ambiental.
    b.plot(kms, r2.values, color=fg.EXTENT["global"]["color"], marker="D", ms=4.2,
           markerfacecolor="white", markeredgewidth=1.3, lw=1.5, label="model")
    b.plot(kms, m.groupby("km").R2_nulo.median().reindex(kms).values,
           color=fg.NEUTRAL["ink"], marker="s", ms=3.6, lw=1.2, ls=(0, (4, 2)),
           label="climate + topography")
    b.plot(kms, c.groupby("km").R2_nulo.median().reindex(kms).values,
           color=fg.NEUTRAL["grid"], marker="o", ms=3.4, lw=1.2, ls=(0, (1, 1.6)),
           label="coordinates")
    cero(b)
    b.set_xscale("log")
    b.set_xticks(kms, [str(k) for k in kms])
    b.set_xlabel("Spatial block size (km)")
    b.set_ylabel(r"$R^2$, median across 9 responses")
    b.legend(loc="upper right", fontsize=6.5)
    b.grid(alpha=0.25, lw=0.4)
    fg.panel(b, "b")

    fig.tight_layout()
    return fg.save_figure(fig, "fig_v4_03_disociacion", FIGS, also_png=True)


# =====================================================================================
def fig04_nulos() -> Path:
    """Las mismas respuestas medidas contra tres lineas base. Es R3 y no existia.

    El resultado: sobre las mismas parcelas, con los mismos bloques y el mismo algoritmo, el
    margen vale +0,003, +0,033 o +0,063 segun que se reste. No hay un valor correcto; hay tres
    defendibles, y un estudio que reporta uno sin nombrar la linea base no reporto una medicion.

    Las tres salen del pool unificado; ver `margenes_nacionales` para por que la del medio se
    deriva de la tabla de significancia y no de la escalera anidada.
    """
    gm, gc, e, cl = margenes_nacionales()

    orden, bandas = por_familia(gc.margen)
    y = np.arange(len(orden))

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 4.4), sharey=False,
                                  gridspec_kw=dict(width_ratios=[1.28, 1.62, 1.02]))

    # Panel a: los NIVELES. Sin ellos el margen no se puede leer: $+0,033$ es el 5 % del
    # ajuste en el segundo eje de composicion y el 43 % en PD q1. Y dice lo que ninguna
    # diferencia puede decir --- que el ajuste mas alto del estudio, 0,695, lo saca casi
    # entero la ubicacion sola, 0,663.
    #
    # Gris hueco = linea base, verde lleno = modelo. El marcador es el del registro: `o`
    # ubicacion, `s` clima, `^` reflectancia, `D` el modelo completo. No hay rampa de
    # luminosidad: son cuatro modelos distintos, no cuatro grados de algo.
    GRIS = fg.NEUTRAL["grid"]
    VERDE = fg.EXTENT["national"]["color"]
    niveles = [
        (gc.R2_nulo.reindex(orden), "location", "o", GRIS, False),
        (cl.R2.reindex(orden),      "climate", "s", GRIS, False),
        (gm.R2.reindex(orden),      "reflectance alone", "^", VERDE, True),
        (gc.R2.reindex(orden),      "reflectance + climate", "D", VERDE, True),
    ]
    for v, lab, mk, col, lleno in niveles:
        a.plot(v.values, y, marker=mk, ms=3.8, ls="none", color=col, label=lab,
               markerfacecolor=col if lleno else "white", markeredgewidth=1.1)
    banda(a, bandas)
    cero(a, horizontal=False)
    a.set_yticks(y, [rot(f) for f in orden], fontsize=7)
    a.set_ylim(-0.7, len(orden) - 0.3)
    a.set_xlabel(r"Out-of-fold $R^2$")
    # Sin titulo de panel: el ancho de `a` no alcanza y con loc="right" el texto choca con
    # la letra, que `fg.panel` pone con loc="left". El pool y el protocolo van al caption,
    # que es donde el lector los busca.
    # Con las familias agrupadas no queda ningun rincon libre dentro del eje: composicion
    # ocupa la derecha abajo, riqueza cruda la derecha arriba y las filas del medio la franja
    # central. La leyenda sale del area de datos y va arriba, corrida para no pisar la letra.
    a.legend(loc="lower left", bbox_to_anchor=(0.17, 1.0), ncol=2, fontsize=5.4,
             frameon=False, handletextpad=0.3, columnspacing=1.0, borderpad=0.1)
    a.grid(axis="x", alpha=0.25, lw=0.4)
    fg.panel(a, "a")

    # Panel b: las DIFERENCIAS, en el mismo orden de respuestas. Las tres van en el verde
    # nacional y las separa el marcador, que es la regla del registro para lineas base que
    # comparten panel: el color ya lo gasta la extension.
    series = [
        # Rotulos cortos: el panel a ya le enseno al lector que `^` es reflectancia sola,
        # `s` clima y `o` el modelo completo, asi que aqui basta decir CONTRA QUE se mide.
        (gm.margen.reindex(orden), "alone, over location", "reflectance"),
        (e.margen.reindex(orden),  "over climate",         "climate"),
        (gc.margen.reindex(orden), "+ climate, over location", "location"),
    ]
    for i, (v, lab, base) in enumerate(series):
        off = (i - 1) * 0.26
        b.plot(v.values, y + off, marker=fg.BASELINE[base]["marker"], ms=4.0, ls="none",
               color=VERDE, markerfacecolor="white" if i < 2 else VERDE,
               markeredgewidth=1.1, label=lab)
    # El intervalo del bootstrap va solo para la serie que titula, o el panel se vuelve ilegible.
    b.hlines(y + 0.26, gc.margen_lo.reindex(orden).values, gc.margen_hi.reindex(orden).values,
             color=VERDE, lw=1.0, alpha=0.5)
    for i, f in enumerate(orden):
        if gc.q_margen.get(f, 1) < 0.05:
            b.text(gc.margen_hi.get(f, 0) + 0.012, i + 0.26, "*", fontsize=8, va="center",
                   color=VERDE)
    cero(b, horizontal=False)
    b.set_yticks(y, [""] * len(y))
    b.set_ylim(-0.7, len(orden) - 0.3)
    # El limite derecho se estira para que los rotulos de familia tengan donde ir sin pisar
    # los asteriscos, que viven en `margen_hi + 0,012`.
    x0, x1 = b.get_xlim()
    b.set_xlim(x0, x1 + 0.17 * (x1 - x0))
    banda(b, bandas, x=b.get_xlim()[1] - 0.010 * (x1 - x0))
    b.set_xlabel(r"Margin ($R^2$ difference)")
    # Arriba a la izquierda: los dos valores muy negativos son de composicion y quedaron
    # abajo al agrupar, asi que ese rincon se libero.
    b.legend(loc="upper left", fontsize=5.6, frameon=False, handletextpad=0.3,
             borderpad=0.1)
    b.grid(axis="x", alpha=0.25, lw=0.4)
    fg.panel(b, "b")

    # La tabla de niveles, que es lo que R3 cita y lo que el suplemento necesita entero.
    niv = pd.DataFrame({
        "faceta": orden,
        "R2_ubicacion": gc.R2_nulo.reindex(orden).round(4).values,
        "R2_clima": cl.R2.reindex(orden).round(4).values,
        "R2_reflectancia": gm.R2.reindex(orden).round(4).values,
        "R2_completo": gc.R2.reindex(orden).round(4).values,
    }).assign(dataset="Chile")
    # El lado global, para que la mediana de los dos niveles se pueda citar de una sola tabla.
    # No tiene columna de reflectancia sola: `global_rf_sweep.csv` no trae ese modelo contra
    # este nulo, y la unica cifra disponible es la media agregada que usa el panel c.
    gw = pd.read_csv(TABLAS / "global_rf_sweep.csv")
    ga = gw[(gw.km == 20) & (gw.modelo == "amb+lsat") & (gw.nulo == "ambiental")]
    gco = gw[(gw.km == 20) & (gw.modelo == "amb+lsat") & (gw.nulo == "coords")] \
        .set_index("faceta").R2_nulo
    glo = pd.DataFrame({
        "faceta": ga.faceta.values,
        "R2_ubicacion": gco.reindex(ga.faceta).round(4).values,
        "R2_clima": ga.R2_nulo.round(4).values,
        "R2_reflectancia": np.nan,
        "R2_completo": ga.R2_modelo.round(4).values,
    }).assign(dataset="sPlotOpen")
    t = pd.concat([niv, glo], ignore_index=True)
    # Las dos razones que cita R3.1bis. Se definen solo donde el ajuste pasa el piso de 0,05:
    # por debajo, dividir por el ajuste del modelo convierte ruido en porcentajes enormes ---
    # pd_inext_q1 ya da 107 % con un ajuste de 0,076.
    vivo = t.R2_completo > 0.05
    t["frac_ubicacion"] = (t.R2_ubicacion / t.R2_completo).where(vivo).round(4)
    t["frac_margen"] = ((t.R2_completo - t.R2_ubicacion) / t.R2_completo).where(vivo).round(4)
    t.assign(procedencia=(
        "scripts/160_figuras_v4.py desde significancia_margen.csv (Chile, pool unificado) y "
        "global_rf_sweep.csv km=20; OOF bajo bloques de 20 km; las dos fracciones solo "
        "donde R2_completo > 0,05")
    ).to_csv(TABLAS / "ajustes_absolutos.csv", index=False)

    # Panel c: el resumen que hace el argumento, ahora en LOS DOS datasets. Las mismas tres
    # comparaciones, con el nulo pareado del lado global --- ver `margenes_globales`, donde
    # esta la razon por la que eso no es un detalle.
    gl = margenes_globales()
    rot_b = ["alone,\nover loc.", "over\nclimate", "+ climate,\nover loc."]
    cv = [gm.margen.median(), e.margen.median(), gc.margen.median()]
    cn = [f"{(gm.q_margen < 0.05).sum()}/16", f"{(e.q_margen < 0.05).sum()}/16",
          f"{(gc.q_margen < 0.05).sum()}/16"]
    gv = [gl["sola"], gl["sobre_clima"], gl["con_clima"]]
    gn = ["mean of 9", f"{gl['sig_clima']}/9", f"{gl['pos_con_clima']}/9 pos."]
    x3, an = np.arange(3), 0.34
    c.bar(x3 - an / 2, cv, width=an, color=fg.EXTENT["national"]["color"], edgecolor="none",
          label="Chile, unified pool")
    c.bar(x3 + an / 2, gv, width=an, facecolor="white", linewidth=1.3,
          edgecolor=fg.EXTENT["global"]["color"], label="sPlotOpen, 20 km blocks")
    for xs, vs, ns, col in [(x3 - an / 2, cv, cn, fg.EXTENT["national"]["color"]),
                            (x3 + an / 2, gv, gn, fg.EXTENT["global"]["color"])]:
        for xi, v, n in zip(xs, vs, ns):
            arriba = v >= 0
            c.text(xi, v + (0.004 if arriba else -0.004),
                   f"{v:+.3f}" + f"\n{n}", ha="center",
                   va="bottom" if arriba else "top", fontsize=5.8, color=col)
    cero(c)
    c.set_xticks(x3, rot_b, fontsize=6.0)
    c.set_ylabel("Median margin across responses")
    c.set_ylim(min(gv) - 0.030, max(max(cv), max(gv)) * 1.55)
    c.legend(loc="upper left", fontsize=5.8, frameon=False)
    c.grid(axis="y", alpha=0.25, lw=0.4)
    fg.panel(c, "c")

    # La tabla que sostiene el caption: ningun numero del tex se escribe a mano.
    nom_b = ["reflectancia sola sobre ubicacion", "reflectancia sobre clima",
             "reflectancia+clima sobre ubicacion"]
    pd.DataFrame([
        dict(comparacion=k, dataset="Chile", margen=round(v, 4), apoyo=n)
        for k, v, n in zip(nom_b, cv, cn)] + [
        dict(comparacion=k, dataset="sPlotOpen", margen=round(v, 4), apoyo=n)
        for k, v, n in zip(nom_b, gv, gn)]).assign(
        procedencia=("scripts/160_figuras_v4.py desde significancia_margen.csv, "
                     "significancia_incremento_clima.csv, global_rf_sweep.csv y "
                     "global_coords_elev.csv; nulo pareado lon/lat/elevacion")
    ).to_csv(TABLAS / "margenes_tres_nulos.csv", index=False)

    fig.tight_layout()
    return fg.save_figure(fig, "fig_v4_04_nulos", FIGS, also_png=True)


# =====================================================================================
def fig05_facetas() -> Path:
    """Margen por variable de respuesta, los dos datasets, contra el nulo ambiental.

    Dos paneles y no uno, porque los sets de respuestas no se solapan y mezclarlos sugeriria
    una correspondencia que no existe. La separacion composicion/cantidad esta limpia en el
    panel b y no en el panel a, y esa asimetria es el resultado.
    """
    # Pool unificado, igual que el panel a de la Fig. 4: la cantidad es la misma de los dos
    # lados de la figura --- lo que la reflectancia agrega sobre clima y topografia --- y los
    # dos lados traen su bootstrap por bloques. Ver `margenes_nacionales`.
    _, _, ch, _ = margenes_nacionales()
    g = pd.read_csv(TABLAS / "global_rf_sweep.csv")
    gl = (g[(g.modelo == "amb+lsat") & (g.nulo == "ambiental") & (g.km == 20)]
          .set_index("faceta"))

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.9),
                              gridspec_kw=dict(width_ratios=[1.12, 1]))

    # Las dos mitades van agrupadas por familia, y eso es lo que las vuelve comparables: los
    # sets de respuestas no se solapan, pero las familias si --- salvo dos, que faltan por una
    # razon de datos y no de diseno. El global no lleva composicion porque la matriz de
    # disimilitud de 50.000 sitios no cabe en memoria, y Chile no lleva la familia funcional
    # porque no hay matriz de rasgos. Verlas ausentes a cada lado es informacion.
    for ax, v, lo, hi, q, fams, ext, tit in [
        (a, ch.margen, ch.margen_lo, ch.margen_hi, ch.q_margen, None, "national",
         f"Chile, {len(ch)} responses, unified pool"),
        (b, gl.margen, gl.margen_lo, gl.margen_hi, gl.q, FAMILIAS_GLOBAL, "global",
         f"sPlotOpen, {len(gl)} responses, $n=13\\,389$"),
    ]:
        orden, bandas = por_familia(v, fams)
        d = v.reindex(orden)
        y = np.arange(len(d))
        banda(ax, bandas)
        ax.hlines(y, lo.reindex(d.index).values, hi.reindex(d.index).values,
                  color=fg.EXTENT[ext]["color"], lw=1.1, alpha=0.55)
        ax.plot(d.values, y, **fg.style(ext))
        for i, f in enumerate(d.index):
            if q.get(f, 1) < 0.05:
                ax.text(hi.get(f, 0) + 0.004, i, "*", fontsize=8, va="center",
                        color=fg.EXTENT[ext]["color"])
        cero(ax, horizontal=False)
        ax.set_yticks(y, [rot(f) for f in d.index], fontsize=7)
        ax.set_ylim(-0.7, len(d) - 0.3)
        x0, x1 = ax.get_xlim()
        ax.set_xlim(x0, x1 + 0.26 * (x1 - x0))
        banda(ax, bandas, x=ax.get_xlim()[1] - 0.012 * (x1 - x0))
        ax.set_xlabel("Margin over climate + topography")
        ax.set_title(tit, fontsize=7.5, loc="right", color=fg.EXTENT[ext]["color"])
        ax.grid(axis="x", alpha=0.25, lw=0.4)
    fg.panel(a, "a")
    fg.panel(b, "b")

    # La mediana por familia, que es la afirmacion que la figura organiza y que R4 cita. Dos
    # celdas quedan vacias a proposito y el CSV las deja en blanco en vez de en cero: la
    # familia funcional no existe en Chile y la composicional no existe en el global.
    filas = []
    for nom, fs in [(CORTO[n_], f_) for n_, f_ in FP.FAMILIAS]:
        d = ch.reindex([f for f in fs if f in ch.index])
        filas.append(dict(familia=nom, dataset="Chile", n=len(d),
                          margen=round(float(d.margen.median()), 4),
                          sig=int((d.q_margen < 0.05).sum())))
    for nom, fs in FAMILIAS_GLOBAL:
        d = gl.reindex([f for f in fs if f in gl.index])
        filas.append(dict(familia=nom, dataset="sPlotOpen", n=len(d),
                          margen=round(float(d.margen.median()), 4),
                          sig=int((d.q < 0.05).sum())))
    pd.DataFrame(filas).assign(procedencia=(
        "scripts/160_figuras_v4.py desde significancia_incremento_clima.csv y "
        "global_rf_sweep.csv km=20; margen sobre clima+topografia, mediana por familia")
    ).to_csv(TABLAS / "margenes_por_familia.csv", index=False)

    fig.tight_layout()
    return fg.save_figure(fig, "fig_v4_05_facetas", FIGS, also_png=True)


# =====================================================================================
def margen_sobre_clima_chile() -> pd.DataFrame:
    """El margen chileno sobre clima+topografia por clase de densidad, los dos protocolos.

    Es la MISMA cantidad que el panel a del global, y hasta `scripts/163` no existia: la tabla
    de `155` solo tiene el nulo geografico, asi que la unica version chilena disponible era el
    margen sobre lon/lat/elevacion. Compararla contra el margen global sobre clima habria sido
    comparar dos cantidades distintas con el mismo rotulo --- el error que este archivo ya
    cometio una vez, ver `margenes_globales`.
    """
    c = pd.read_csv(TABLAS / "optimismo_conjuntos.csv")
    c = c[~c.faceta.isin(PISO_SUPRIME)]
    t = c.pivot_table(index=["faceta", "estrato"], columns="conjunto",
                      values=["R2_bloques", "R2_aleatorio"], aggfunc="mean")
    return pd.DataFrame({
        "bloques": t[("R2_bloques", "amb+lsat")] - t[("R2_bloques", "ambiental")],
        "aleatorio": t[("R2_aleatorio", "amb+lsat")] - t[("R2_aleatorio", "ambiental")],
    }).reset_index()


def fig06_aleatoria() -> Path:
    """Bajo folds aleatorios el margen desaparece donde el muestreo es denso, en los dos datasets.

    Cierra el argumento: el mecanismo que infla el puntaje tambien borra la cantidad que el
    paper reporta, y solo bajo el protocolo que el paper no usa. El panel b es el mecanismo ---
    el nulo gana mas que el modelo al pasar a folds aleatorios, en las cinco clases.

    El panel a lleva los dos datasets desde que `scripts/163` da el margen chileno sobre la
    MISMA linea base ambiental. El panel b se queda global porque su tercera serie es el nulo
    de coordenadas, que es el caso extremo y el que explica el mecanismo; las tres cifras
    chilenas equivalentes van al caption y a `margen_aleatoria_densidad.csv`.
    """
    agr = pd.read_csv(TABLAS / "densidad_global.csv")
    x = np.arange(len(DENSIDAD))

    def serie(cantidad, conjunto, km):
        d = agr[(agr.cantidad == cantidad) & (agr.conjunto == conjunto) & (agr.km == km)]
        return d.set_index("densidad").valor.reindex(DENSIDAD).values

    ch = margen_sobre_clima_chile()
    cb = ch.groupby("estrato").bloques.median().reindex(DENSIDAD).values
    ca = ch.groupby("estrato").aleatorio.median().reindex(DENSIDAD).values
    gb, ga = serie("margen_ambiental", "amb+lsat", "20"), serie("margen_ambiental", "amb+lsat", "random")

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.0))

    # Color dice el dataset y el trazo dice el protocolo: continuo bloques, discontinuo
    # aleatorio. Es la unica combinacion que deja leer las cuatro curvas sin una segunda
    # leyenda, porque el color ya esta establecido por las figuras 1 y 2.
    # Dentro de este panel el color ya dice el dataset, asi que el relleno queda libre y lo
    # toma el PROTOCOLO: marcador lleno bloques, hueco aleatorio. Con la regla del registro
    # --- hueco para la replica independiente --- las dos curvas globales quedaban distinguidas
    # solo por el trazo, que a este tamano no alcanza.
    for ext, vb, va in [("national", cb, ca), ("global", gb, ga)]:
        col, nom = fg.EXTENT[ext]["color"], "Chile" if ext == "national" else "sPlotOpen"
        a.plot(x, vb, **fg.style(ext, line=True, linewidth=1.6, linestyle="-",
                                 markerfacecolor=col, markeredgewidth=0),
               label=f"{nom}, 20 km blocks")
        a.plot(x, va, **fg.style(ext, line=True, linewidth=1.6, linestyle=(0, (4, 2)),
                                 markerfacecolor="white", markeredgewidth=1.3),
               label=f"{nom}, random folds")
        a.fill_between(x, va, vb, color=col, alpha=0.10, lw=0)
    cero(a)
    a.set_xticks(x, DENS_ROT)
    a.set_xlabel("Distance to nearest plot (km)")
    a.set_ylabel("Margin over climate + topography\n(median across responses)")
    a.set_ylim(-0.030, 0.064)
    a.annotate("margin erased where sampling is dense\n"
               r"$p=0.018$ in Chile and $p=0.0078$ globally", (0.40, 0.045),
               xycoords="axes fraction", fontsize=6.3, color=fg.NEUTRAL["grid"])
    a.legend(loc="upper left", fontsize=5.8, frameon=False, ncol=2, columnspacing=1.0)
    a.grid(alpha=0.25, lw=0.4)
    fg.panel(a, "a")

    # Panel b: el mecanismo. Cuanto gana cada cosa al pasar de bloques a folds aleatorios.
    anchos = 0.26
    for i, (conj, cant, lab, col) in enumerate([
        ("amb+lsat",  "R2_modelo", "model (climate + topo. + reflectance)", fg.NEUTRAL["ink"]),
        ("ambiental", "R2_nulo",   "null: climate + topography", fg.EXTENT["global"]["color"]),
        ("coords",    "R2_nulo",   "null: coordinates", fg.NEUTRAL["grid"]),
    ]):
        gana = serie(cant, conj, "random") - serie(cant, conj, "20")
        b.bar(x + (i - 1) * anchos, gana, width=anchos, color=col, edgecolor="none",
              alpha=0.9, label=lab)
    cero(b)
    b.set_xticks(x, DENS_ROT)
    b.set_xlabel("Distance to nearest plot (km)")
    b.set_ylabel(r"$R^2$ gained by using random folds")
    b.set_title("sPlotOpen", fontsize=7.5, loc="right", color=fg.EXTENT["global"]["color"])
    b.legend(loc="upper right", fontsize=6.3)
    b.grid(axis="y", alpha=0.25, lw=0.4)
    fg.panel(b, "b")

    # La tabla del caption y de R5, los dos datasets y los dos protocolos.
    filas = []
    for nom, vb, va in [("Chile", cb, ca), ("sPlotOpen", gb, ga)]:
        for proto, v in [("bloques", vb), ("aleatorio", va)]:
            filas.append(dict(dataset=nom, protocolo=proto,
                              **{f"margen_{k}": round(float(z), 4)
                                 for k, z in zip(DENSIDAD, v)}))
    gan = pd.read_csv(TABLAS / "optimismo_conjuntos.csv")
    gan = gan[~gan.faceta.isin(PISO_SUPRIME)]
    for cj in ["amb+lsat", "ambiental", "coords_elev"]:
        v = (gan[gan.conjunto == cj].groupby(["faceta", "estrato"]).optimismo.mean()
             .reset_index().groupby("estrato").optimismo.median().reindex(DENSIDAD))
        filas.append(dict(dataset="Chile", protocolo=f"gana_{cj}",
                          **{f"margen_{k}": round(float(z), 4)
                             for k, z in zip(DENSIDAD, v.values)}))
    pd.DataFrame(filas).assign(
        procedencia=("scripts/160_figuras_v4.py desde optimismo_conjuntos.csv (scripts/163) "
                     "y densidad_global.csv; margen de amb+lsat sobre ambiental")
    ).to_csv(TABLAS / "margen_aleatoria_densidad.csv", index=False)

    # Los contrastes pareados que cita R5. Van a su propia tabla porque son pruebas y no
    # medianas, y porque ningun numero del tex puede quedar sin CSV detras. El par es la
    # RESPUESTA: la misma faceta en la clase densa y en la dispersa, que es lo que vuelve
    # comparable la diferencia aunque los dos subconjuntos tengan varianzas distintas.
    from scipy.stats import wilcoxon
    w = ch.pivot(index="faceta", columns="estrato")
    pruebas = []
    for proto in ("bloques", "aleatorio"):
        d, e = w[(proto, DENSIDAD[0])].dropna(), w[(proto, DENSIDAD[-1])].dropna()
        i = d.index.intersection(e.index)
        pruebas.append(dict(dataset="Chile", protocolo=proto, denso=round(d[i].median(), 4),
                            disperso=round(e[i].median(), 4),
                            denso_mayor=int((d[i] > e[i]).sum()), n=len(i),
                            wilcoxon_p=round(float(wilcoxon(d[i], e[i]).pvalue), 4)))
    pd.DataFrame(pruebas).assign(
        procedencia=("scripts/160_figuras_v4.py desde optimismo_conjuntos.csv; Wilcoxon "
                     "pareado por respuesta entre la clase mas densa y la mas dispersa")
    ).to_csv(TABLAS / "margen_aleatoria_tests.csv", index=False)

    fig.tight_layout()
    return fg.save_figure(fig, "fig_v4_06_aleatoria", FIGS, also_png=True)


def main() -> None:
    fg.set_paper_style()
    for f in [fig01_diseno, fig02_optimismo, fig03_disociacion, fig04_nulos,
              fig05_facetas, fig06_aleatoria]:
        p = f()
        print(f"-> {p.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
