#!/usr/bin/env python3
"""Las figuras de la escalera anidada y de la calibracion por inyeccion.

Dos figuras, por dos razones distintas.

LA PRINCIPAL (`fig_v4_07_escalera`) lleva el resultado que ninguna figura del manuscrito
contiene: el aporte de la reflectancia SOBRE ubicacion+clima existe, es local, y vive en las
facetas de identidad --- no en las de cantidad. Tres paneles, y el tercero no es decoracion: es
el control que impide la objecion previsible. Las celdas con suficientes vecinas no son una
muestra del pais (a 1 km son 99,5 % Parcelas-CL), asi que "escala" podria ser un alias de
"inventario". El panel c mide el mismo peldano en cada red por separado.

LA DEL SUPLEMENTO (`fig_v4_s_calibracion`) no reporta un resultado, reporta una garantia. El
cero de la riqueza solo es citable con la potencia al lado: el protocolo detecta rho = 0,10 con
potencia 0,80, y a rho = 0,05 la potencia es 0,70 con limite inferior 0,49. Sin esa figura, "la
reflectancia no predice riqueza" es ausencia de evidencia disfrazada de evidencia de ausencia.

Convenciones. La escala es una dimension nueva y se codifica con las tintas de `fg.shades`
sobre la extension nacional, no con marcadores nuevos: los marcadores ya estan tomados por la
extension del estudio y reusarlos los volveria ambiguos. El separador decimal es el punto, como
en el resto de las figuras del paper --- cambiarlo es una decision global pendiente, no de esta
figura.

Entradas: `results/tables/escala_por_red.csv`, `results/tables/calibracion_umbral.csv`.
Salidas: `results/figures/fig_v4_07_escalera.{pdf,png}`,
         `results/figures/fig_v4_s_calibracion.{pdf,png}`,
         `results/tables/escalera_figura.csv` (los numeros que el caption cita).

Uso:
    python scripts/174_figuras_escalera.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from biodiv import bloques as BQ                                            # noqa: E402
from biodiv import facetas_paper as FP                                      # noqa: E402
from biodiv import figures as fg                                            # noqa: E402

M160 = BQ.importar_script("m160", RAIZ / "scripts" / "160_figuras_v4.py")
TABLAS, FIGS = RAIZ / "results" / "tables", RAIZ / "results" / "figures"

#: El peldano que decide. Los otros tres son contexto: lo que el clima agrega sobre la
#: posicion, lo que el sensor agrega sobre la posicion sola, y si el clima sigue aportando una
#: vez puesto el sensor.
DECIDE = "sensor sobre ubicacion+clima"

ROTULO = {
    "clima sobre ubicacion": "climate over location",
    "sensor sobre ubicacion": "reflectance over location",
    "sensor sobre ubicacion+clima": "reflectance over location + climate",
    "clima dado el sensor": "climate given reflectance",
}
RED = {"todas": "all cells", "parcelas_cl": "Parcelas-CL cells",
       "living_trees": "Living Trees cells"}

#: El trazo separa los peldanos ADEMAS del tono. Cuatro tonos del mismo verde no se distinguen
#: cuando las series se cruzan, que es lo que pasa aqui entre 1 y 5 km.
TRAZO = ["-", (0, (4, 2)), (0, (1, 1.6)), (0, (5, 2, 1, 2))]


def num(x: float, d: int = 3, signo: bool = True) -> str:
    """El formato numerico de las figuras: PUNTO decimal, igual que el manuscrito.

    Antes se llamaba `coma` y convertia el punto en coma. El 2026-10-20 el `.tex` paso entero
    al punto decimal, y los ejes de matplotlib ya lo usaban por defecto: las unicas comas del
    repertorio grafico eran las dos etiquetas que pasaban por aqui y una de `scripts/160`.
    """
    f = f"{{:+.{d}f}}" if signo else f"{{:.{d}f}}"
    return f.format(x)


def escalas(t: pd.DataFrame) -> list[str]:
    """Las escalas en orden, leidas de la tabla y no escritas a mano: con `--radios` distinto
    una lista literal dejaria filas fuera del dibujo sin decirlo."""
    km = sorted({float(e.split()[0]) for e in t.escala.unique() if e != "global"})
    return ["global"] + [f"{k:g} km" for k in km]


def serie(ax, x, v, tono, trazo, marcador, rotulo) -> None:
    """Una serie contra la escala, con el punto GLOBAL suelto del resto.

    Unir el global con el de 1 km dibujaria una pendiente entre dos cosas que no estan en un
    continuo: el global no es "una celda muy grande", es la ausencia de centrado por celda. La
    linea empieza en el primer radio y el global queda como marcador aparte.
    """
    ax.plot(x[1:], v[1:], color=tono, ls=trazo, marker=marcador, ms=3.8, lw=1.2,
            label=rotulo)
    ax.plot(x[:1], v[:1], color=tono, ls="none", marker=marcador, ms=3.8)


def separador(ax) -> None:
    """El filete que separa el global de las escalas locales."""
    ax.axvline(0.5, color=fg.NEUTRAL["hair"], lw=0.8)


def fig07_escalera(t: pd.DataFrame) -> Path:
    orden_esc = escalas(t)
    x = np.arange(len(orden_esc))
    tonos = fg.shades("national", len(FP.PELDANOS))

    fig = plt.figure(figsize=(7.1, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], width_ratios=[1, 1],
                          hspace=0.42, wspace=0.30)
    a = fig.add_subplot(gs[0, 0])
    c = fig.add_subplot(gs[0, 1])
    b = fig.add_subplot(gs[1, :])

    # Panel a: los cuatro peldanos contra la escala. La mediana entre facetas, que es la
    # afirmacion agregada; el detalle por faceta esta en el panel b y no se resume aqui.
    todas = t[t.estrato == "todas"]
    for (nombre, _con, _sin), tono, trazo in zip(FP.PELDANOS, tonos, TRAZO):
        m = (todas[todas.peldano == nombre].groupby("escala").delta.median()
             .reindex(orden_esc))
        serie(a, x, m.values, tono, trazo, "o", ROTULO[nombre])
    separador(a)
    M160.cero(a)
    a.set_xticks(x, orden_esc, fontsize=6.2)
    a.set_ylabel("Median increment across responses")
    # Abajo a la derecha: arriba a la izquierda la caja tapaba los cuatro puntos globales,
    # que son justo los que muestran que clima y reflectancia valen lo mismo sobre la posicion.
    # Con otra configuracion del bosque las curvas ocupan tambien esa esquina, asi que la
    # leyenda va en una franja propia sobre los datos.
    a.set_ylim(top=a.get_ylim()[1] * 1.38)
    a.legend(fontsize=5.4, frameon=False, loc="upper right", ncol=2, columnspacing=0.8,
             handlelength=1.5, borderaxespad=0.2)
    a.grid(axis="y", alpha=0.25, lw=0.4)
    fg.panel(a, "a")

    # Panel c: el control de confusion. Mismo peldano, cada red por separado. Si las dos dan
    # positivo, la escala no es un alias del inventario --- que es la unica forma de que el
    # resultado local sobreviva a un revisor que mire de donde salen las celdas.
    dec = t[t.peldano == DECIDE]
    for (estrato, rotulo), tono, trazo in zip(RED.items(), fg.shades("national", 3), TRAZO):
        m = (dec[dec.estrato == estrato].groupby("escala").delta.median()
             .reindex(orden_esc))
        serie(c, x, m.values, tono, trazo, "s", rotulo)
    separador(c)
    M160.cero(c)
    c.set_xticks(x, orden_esc, fontsize=6.2)
    c.set_ylabel("Median increment")
    c.set_title("reflectance over location + climate", fontsize=6.8, loc="right",
                color=fg.EXTENT["national"]["color"])
    c.legend(fontsize=5.4, frameon=False, loc="upper left")
    c.grid(axis="y", alpha=0.25, lw=0.4)
    fg.panel(c, "c")

    # Panel b: faceta por faceta a las dos escalas que tienen senal, con el intervalo del
    # bootstrap por bloques y el asterisco de BH. Las dos escalas van en UN panel y no en dos
    # porque la comparacion que importa es entre ellas, y 16 filas por dos paneles obligaria a
    # saltar la vista entre ejes distintos.
    pares = [e for e in orden_esc if e != "global"][-2:]
    base = dec[(dec.estrato == "todas") & (dec.escala == pares[-1])].set_index("faceta")
    orden, bandas = M160.por_familia(base.delta)
    y = np.arange(len(orden))
    M160.banda(b, bandas)
    for k, (esc, tono) in enumerate(zip(pares, fg.shades("national", 2))):
        d = dec[(dec.estrato == "todas") & (dec.escala == esc)].set_index("faceta") \
            .reindex(orden)
        off = (k - 0.5) * 0.30
        b.hlines(y + off, d.delta_lo.values, d.delta_hi.values, color=tono, lw=1.0,
                 alpha=0.6)
        b.plot(d.delta.values, y + off, color=tono, marker="o", ms=4.0, ls="none",
               markeredgecolor=tono, label=esc)
        for i, f in enumerate(orden):
            if d.q_delta.get(f, 1) < 0.05:
                b.text(d.delta_hi.get(f, 0) + 0.004, y[i] + off, "*", fontsize=8,
                       va="center", color=tono)
    M160.cero(b, horizontal=False)
    b.set_yticks(y, [M160.rot(f) for f in orden], fontsize=7)
    b.set_ylim(-0.7, len(orden) - 0.3)
    x0, x1 = b.get_xlim()
    b.set_xlim(x0, x1 + 0.22 * (x1 - x0))
    M160.banda(b, bandas, x=b.get_xlim()[1] - 0.012 * (x1 - x0))
    b.set_xlabel("Increment of reflectance over location + climate, within neighborhoods")
    b.legend(fontsize=5.8, frameon=False, loc="lower left", title="cell side",
             title_fontsize=5.8)
    b.grid(axis="x", alpha=0.25, lw=0.4)
    fg.panel(b, "b")

    return fg.save_figure(fig, "fig_v4_07_escalera", FIGS, also_png=True)


def figs_calibracion(u: pd.DataFrame) -> Path:
    """La curva de calibracion y la potencia, en la celda principal del diseno."""
    pr = u[(u.particion == 0) & (u.forma == u.forma.iloc[0])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.1))
    tonos = fg.shades("national", pr.escala.nunique())

    for (esc, g), tono in zip(pr.groupby("escala", sort=False), tonos):
        g = g.sort_values("rho")
        a.errorbar(g.rho_emp_medio, g.delta_medio, yerr=g.delta_sd, color=tono,
                   marker="o", ms=3.8, lw=1.2, capsize=2, elinewidth=0.8, label=esc)
        # El corte del nulo: por debajo de esa linea un incremento no se distingue de cero
        # bajo este protocolo, y es lo que convierte la curva en una cota.
        a.axhline(float(g.corte_nulo.iloc[0]), color=tono, lw=0.7, ls=(0, (1, 1.6)))
        b.plot(g.rho, g.potencia, color=tono, marker="o", ms=3.8, lw=1.2, label=esc)
        b.fill_between(g.rho, g.potencia_inf, g.potencia, color=tono, alpha=0.18, lw=0)

    lim = [0, float(pr.rho_emp_medio.max()) * 1.05]
    a.plot(lim, lim, color=fg.NEUTRAL["zero"], lw=0.7, ls=(0, (4, 2)),
           label="no attenuation")
    a.plot([], [], color=fg.NEUTRAL["zero"], lw=0.7, ls=(0, (1, 1.6)),
           label=r"null cutoff (mean $+1.645\,$sd)")
    a.set_xlabel(r"True variance fraction $\rho$ of the injected signal")
    a.set_ylabel("Estimated increment")
    a.legend(fontsize=5.6, frameon=False, loc="upper left")
    a.grid(alpha=0.25, lw=0.4)
    fg.panel(a, "a")

    b.axhline(float(pr.objetivo.iloc[0]), color=fg.NEUTRAL["zero"], lw=0.7,
              ls=(0, (4, 2)))
    b.text(float(pr.rho.max()), float(pr.objetivo.iloc[0]) + 0.02,
           f"target {num(float(pr.objetivo.iloc[0]), 2, False)}", ha="right",
           fontsize=5.6, color=fg.NEUTRAL["zero"])
    # En rho = 0 la "potencia" es la tasa de falsos positivos, que por construccion del corte
    # ronda 0,05. Decirlo evita leer ese punto como potencia residual.
    b.annotate("false positives\nat $\\rho=0$", xy=(0, float(pr.potencia.iloc[0])),
               xytext=(0.012, 0.26), fontsize=5.6, color=fg.NEUTRAL["zero"],
               arrowprops=dict(arrowstyle="-", lw=0.6, color=fg.NEUTRAL["zero"]))
    b.set_xlabel(r"True variance fraction $\rho$")
    b.set_ylabel("Power (band: 95 % lower bound)")
    b.set_ylim(-0.03, 1.05)
    b.legend(fontsize=5.6, frameon=False, loc="upper left")
    b.grid(alpha=0.25, lw=0.4)
    fg.panel(b, "b")

    fig.tight_layout()
    return fg.save_figure(fig, "fig_v4_s_calibracion", FIGS, also_png=True)


def tabla_caption(t: pd.DataFrame, u: pd.DataFrame) -> None:
    """Los numeros que los captions citan. Ninguno se escribe a mano en el tex."""
    dec = t[t.peldano == DECIDE]
    filas = []
    for estrato in RED:
        for esc in escalas(t):
            d = dec[(dec.estrato == estrato) & (dec.escala == esc)]
            if d.empty:
                continue
            filas.append(dict(peldano=DECIDE, estrato=estrato, escala=esc,
                              n_facetas=len(d),
                              delta_mediano=round(float(d.delta.median()), 4),
                              facetas_q05=int((d.q_delta < 0.05).sum()),
                              n_mediano=int(d.n.median()),
                              celdas_medianas=int(d.n_celdas.median())))
    pr = u[u.particion == 0]
    for _, r in pr.iterrows():
        filas.append(dict(peldano="calibracion", estrato=r.forma, escala=r.escala,
                          rho=r.rho, delta_mediano=round(float(r.delta_medio), 4),
                          potencia=round(float(r.potencia), 3),
                          potencia_inf=round(float(r.potencia_inf), 3),
                          corte_nulo=round(float(r.corte_nulo), 4),
                          fuga_r2=round(float(r.fuga_r2), 4),
                          techo_r2=round(float(r.techo_r2), 4)))
    pd.DataFrame(filas).assign(procedencia=(
        "scripts/174_figuras_escalera.py desde escala_por_red.csv y calibracion_umbral.csv")
    ).to_csv(TABLAS / "escalera_figura.csv", index=False)


def main() -> None:
    fg.set_paper_style()
    t = pd.read_csv(TABLAS / "escala_por_red.csv")
    u = pd.read_csv(TABLAS / "calibracion_umbral.csv")
    print(fig07_escalera(t))
    print(figs_calibracion(u))
    tabla_caption(t, u)
    print(TABLAS / "escalera_figura.csv")


if __name__ == "__main__":
    main()
