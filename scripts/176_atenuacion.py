#!/usr/bin/env python3
"""La atenuacion del estimador, y la unica conversion a senal verdadera que esta identificada.

ESTA TABLA EXISTE PARA SACAR DOS NUMEROS DE UN `print`. `scripts/173_calibracion_inyeccion.py`
imprime la pendiente de atenuacion y la divide por un `0,017` ESCRITO A MANO en el formato de
la linea (`173:523`). Los dos tienen que estar en un CSV antes de entrar al manuscrito, y el
segundo tiene que salir de `escala_por_red.csv` y no de la memoria de quien escribio el print.

La pendiente va por minimos cuadrados POR EL ORIGEN sobre los rho positivos:

    pendiente = sum(abscisa * delta) / sum(abscisa^2)

Por el origen y no con intercepto porque el nulo ya esta medido aparte --- `nulo_media`, y vale
+0,0013 global y +0,0021 local en la celda principal --- y dejar un intercepto libre lo
estimaria dos veces con seis puntos. Y `rho_emp` y no `rho` porque la fraccion de varianza que
de verdad queda en la respuesta despues de ortogonalizar no es la nominal.

CADA ESCALA LLEVA SU PROPIA ABSCISA, Y ESO CORRIGE A `scripts/173`. El $R^2$ local se calcula
sobre series centradas por celda, asi que la fraccion de varianza inyectada que sobrevive al
centrado no es la global: 173 la mide y la guarda en `rho_local_emp`, y su propio docstring
dice que "esa es la abscisa correcta de la curva local" (`173:40`). Pero su bucle de informe
(`173:520`) regresa las DOS curvas contra `rho_emp_medio`. Aqui se emparejan:

    delta_global  contra  rho_emp_medio          porque su R2 no esta centrado por celda
    delta_local   contra  rho_local_emp_medio    porque el suyo si

La correccion no es cosmetica. A 10 km `rho_local_emp` vale 0,092 donde el nominal vale 0,100,
asi que la pendiente local sube de 0,422 a 0,463 --- un 10 % --- y todo rho implicado baja en la
misma proporcion. La pendiente global no se mueve: 0,414 con las dos abscisas seria un error en
el otro sentido, porque su $R^2$ no se centra por celda.

LA PENDIENTE NO ES TRANSFERIBLE ENTRE RESPUESTAS, Y ESO MANDA SOBRE TODO EL RESTO. La primera
version de este script dividia la mediana del peldano ENTRE facetas, y los deltas de `mpd`,
`isomap2` y `lcbd`, por la pendiente medida inyectando en una respuesta con la forma de
`hill_q0_unified`. Los propios datos lo desmienten: con `lcbd_count_sorensen` como campo de
inyeccion la pendiente global es $-0,267$ y a 10 km es $+0,539$, contra $+0,414$ y $+0,422$ con
`hill_q0_unified`. Una fraccion de varianza inyectada y su pendiente dependen de la escala, la
varianza y el modelo de la respuesta, asi que convertir el delta de una faceta con la pendiente
de otra puede dar varios rho incompatibles para el mismo numero.

Por eso aqui solo se emite `rho_implicado` cuando la faceta ES el campo de inyeccion de esa
misma calibracion y a la misma escala --- hoy, `hill_q0_unified` y `lcbd_count_sorensen` --- y
para el resto la columna va vacia con el motivo al lado. La mediana entre facetas se conserva
como `delta_observado_mediano` SIN rho: es un resumen del peldano, no una respuesta calibrada.

Y LA CONVERSION ES DESCRIPTIVA, NO UN ESTIMADOR. `delta / pendiente` es un cociente cuyo
denominador se estimo con cinco niveles positivos de rho, asi que la incertidumbre de la
pendiente queda invertida y el cociente no es insesgado ni estable en general; tampoco propaga
el intervalo de bootstrap del delta. No lleva intervalo porque un intervalo honesto exige un
bootstrap anidado sobre la inyeccion que esta calibracion no corrio. Se publica como lo que es:
una conversion descriptiva que sirve para situar un delta frente al umbral de deteccion, con el
rango entre particiones --- que esta en las filas de esta misma tabla --- como unica medida de
su estabilidad.

Salidas:
    `results/tables/calibracion_atenuacion.csv`      una fila por (particion, forma, escala)
    `results/tables/calibracion_supervivientes.csv`  las facetas con q < 0,05 del peldano

Uso:
    python scripts/176_atenuacion.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from biodiv import facetas_paper as FP                                      # noqa: E402

TABLAS = RAIZ / "results" / "tables"
SALIDA = TABLAS / "calibracion_atenuacion.csv"

#: El peldano cuya mediana se contrasta contra la curva. El nombre sale de `facetas_paper` y no
#: de una cadena local: esa cadena entra en la semilla del bootstrap de `scripts/172`, asi que
#: una copia desactualizada no falla --- selecciona un marco vacio y escribe una tabla vacia.
PELDANO = FP.DECIDE

#: La particion de referencia para la tabla de supervivientes. Es la unica con 20 draws por
#: rho --- las otras dos tienen 8 ---, asi que es la unica cuyo limite inferior de potencia
#: puede alcanzar el objetivo de 0,8.
PARTICION_REF = 0

SIN_CALIBRACION = "sin calibracion propia: la pendiente no es transferible entre respuestas"
PENDIENTE_NEGATIVA = "pendiente negativa: la calibracion de esta respuesta no identifica rho"


#: La abscisa de cada curva: el nominal efectivo para la global, el que sobrevive al centrado
#: por celda para la local. Cualquier escala que no sea `global` es un tramo centrado por celda.
def abscisa_de(escala: str) -> str:
    return "rho_emp_medio" if escala == "global" else "rho_local_emp_medio"


def pendiente_por_el_origen(g: pd.DataFrame, abscisa: str) -> float:
    """Minimos cuadrados por el origen de `delta_medio` contra `abscisa`.

    Se escribe con la expresion a mano y sobre las filas de `rho > 0` --- en vez de llamar a
    `np.polyfit` --- porque `polyfit` ajustaria un intercepto y el nulo ya esta medido aparte.
    """
    pos = g[g.rho > 0]
    x = pos[abscisa]
    return float((x * pos.delta_medio).sum() / (x ** 2).sum())


def convertir(delta: float, pend: float) -> tuple[float, str]:
    """El rho que implica `delta` bajo `pend`, o `nan` con el motivo si no esta identificado."""
    if not np.isfinite(delta):
        return np.nan, SIN_CALIBRACION
    if pend <= 0:
        return np.nan, PENDIENTE_NEGATIVA
    return delta / pend, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, default=SALIDA)
    a = ap.parse_args()

    u = pd.read_csv(TABLAS / "calibracion_umbral.csv")
    r = pd.read_csv(TABLAS / "escala_por_red.csv")

    dec = r[(r.estrato == "todas") & (r.peldano == PELDANO)]
    assert not dec.empty, "no hay filas del peldano en el estrato `todas`"
    # `delta` por (faceta, escala): la unica via para una conversion identificada es casar la
    # faceta con la `forma` que se inyecto, asi que hace falta el delta por faceta y no solo la
    # mediana.
    por_faceta = dec.set_index(["faceta", "escala"]).delta
    mediana = dec.groupby("escala").delta.median()

    proc = ("scripts/176_atenuacion.py desde calibracion_umbral.csv (pendiente por el origen "
            "sobre rho_emp_medio) y escala_por_red.csv; rho solo cuando faceta == forma")
    filas = []
    for (part, forma, esc), g in u.groupby(["particion", "forma", "escala"]):
        if not len(g[g.rho > 0]):
            continue
        abscisa = abscisa_de(esc)
        pend = pendiente_por_el_origen(g, abscisa)
        alcanza = g[g.alcanza_objetivo]
        propio = float(por_faceta.get((forma, esc), np.nan))
        rho, motivo = convertir(propio, pend)
        filas.append({
            "particion": part, "forma": forma, "escala": esc,
            "pendiente_atenuacion": pend, "abscisa": abscisa,
            "nulo_media": g.nulo_media.iloc[0], "nulo_sd": g.nulo_sd.iloc[0],
            "corte_nulo": g.corte_nulo.iloc[0],
            "umbral_potencia_80": alcanza.rho.min() if len(alcanza) else np.nan,
            "peldano_observado": PELDANO,
            # La faceta cuyo nombre coincide con `forma`: su delta SI se puede convertir.
            "delta_faceta_propia": propio,
            "rho_implicado_propio": rho,
            "motivo_sin_rho": motivo,
            # La mediana entre las 16 facetas del peldano, SIN rho: resume el peldano y no
            # corresponde a ninguna respuesta calibrada.
            "delta_observado_mediano": float(mediana.get(esc, np.nan)),
            "fuga_r2": g.fuga_r2.iloc[0], "techo_r2": g.techo_r2.iloc[0],
            "n_rho": int(len(g[g.rho > 0]))})

    t = pd.DataFrame(filas).sort_values(["forma", "escala", "particion"])
    t["procedencia"] = proc

    # Las facetas que sobreviven BH. Solo las que son su propio campo de inyeccion llevan rho;
    # para el resto va el motivo, porque una columna vacia sin explicacion se rellena sola en
    # la cabeza del lector.
    ref = (t[t.particion == PARTICION_REF]
           .set_index(["forma", "escala"])[["pendiente_atenuacion", "corte_nulo",
                                            "umbral_potencia_80"]])
    sfilas = []
    for _, f in dec[dec.q_delta < 0.05].iterrows():
        clave = (f.faceta, f.escala)
        tiene = clave in ref.index
        b = ref.loc[clave] if tiene else None
        rho, motivo = (convertir(f.delta, b.pendiente_atenuacion) if tiene
                       else (np.nan, SIN_CALIBRACION))
        sfilas.append({
            "faceta": f.faceta, "familia": f.familia, "escala": f.escala,
            "delta": f.delta, "delta_lo": f.delta_lo, "delta_hi": f.delta_hi,
            "q_delta": f.q_delta,
            "calibracion_propia": tiene,
            "pendiente_atenuacion": b.pendiente_atenuacion if tiene else np.nan,
            "corte_nulo": b.corte_nulo if tiene else np.nan,
            "umbral_potencia_80": b.umbral_potencia_80 if tiene else np.nan,
            "rho_implicado": rho, "motivo_sin_rho": motivo})
    # Si `calibracion_umbral.csv` se regenera con otro `--formas`, `ref` queda vacio y todas
    # las facetas pierden su conversion en silencio. Vacio del todo es otra cosa y es un error.
    assert sfilas, "ningun superviviente del peldano: revisar PELDANO contra escala_por_red.csv"
    s = pd.DataFrame(sfilas).sort_values(["escala", "faceta"])
    s["procedencia"] = proc

    a.salida.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.salida, index=False)
    s.to_csv(a.salida.with_name("calibracion_supervivientes.csv"), index=False)
    print(t.drop(columns=["procedencia", "peldano_observado"]).round(4).to_string(index=False))
    print()
    print(s.drop(columns=["procedencia", "familia"]).round(4).to_string(index=False))
    print(f"\n-> {a.salida}\n-> {a.salida.with_name('calibracion_supervivientes.csv')}")


if __name__ == "__main__":
    main()
