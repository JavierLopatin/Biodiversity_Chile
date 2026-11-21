#!/usr/bin/env python3
"""Cuanto tiene que valer una senal de reflectancia para que este protocolo la vea.

EL PROBLEMA QUE RESUELVE. El manuscrito reporta incrementos chicos y varios ceros --- la
riqueza no gana nada sobre ubicacion+clima ---, y un cero sin potencia declarada no es un
resultado: es ausencia de evidencia. Un revisor puede contestar "su protocolo no habria visto
el efecto aunque estuviera" y no hay con que responderle. Esto es la respuesta: se inyecta una
senal de tamano CONOCIDO que la linea base no puede explicar, se corre el mismo protocolo sin
cambiarle nada, y se mide cuanto recupera. De ahi salen las dos cifras que faltan:

    la atenuacion   cuanto estima el protocolo cuando la verdad vale rho
    el umbral       el rho mas chico que el protocolo detecta con la potencia pedida

Con eso, cada cero del paper pasa de "no encontramos" a "no hay un efecto mayor que X".

LA SENAL, una proyeccion y nada mas. Tiene que ser algo que la reflectancia pueda predecir y
que la posicion con el clima no. Se toma la primera componente principal del geomediano y se le
quita su PROYECCION sobre el span lineal de la linea base: sus propias columnas mas un polinomio
de grado `--grado` en lon/lat. Lo que queda sigue siendo una funcion de las bandas, y el techo
medido --- cuanto recupera de ella un modelo CON reflectancia --- es 0,49 a 0,62 segun la
particion. Lo que falta hasta 1 es perdida del bosque y de la validacion cruzada, que es justo
lo que se quiere medir.

La fuga --- cuanto recupera de la senal la linea base, por via no lineal, que la proyeccion no
puede quitar --- no se supone nula: se mide por particion y sale +0,03 a +0,11. Positiva es la
direccion declarable, porque atenua el incremento y deja el umbral conservador. El docstring de
`senal_pura` lleva la tabla de las seis construcciones que se probaron y por que las otras cinco
dan fuga negativa, que es la direccion que no sirve.

LA RESPUESTA SIMULADA, con fracciones de varianza EXACTAS. Las tres partes se ortogonalizan
entre si antes de combinarse, sobre la mascara final y no antes:

    y = sqrt(gamma) * s   +  sqrt(rho) * u  +  sqrt(1 - gamma - rho) * e

Sin ortogonalizar, las covarianzas entraban en Var(y) y `rho` no era la fraccion inyectada ---
con la correlacion medida de -0,046 entre campo y senal, Var(y) daba 0,989 en vez de 1. Ahora
`s`, `u` y `e` son ortogonales y de varianza 1 sobre la mascara, asi que `rho` ES la fraccion.
Y como el R2 local se calcula sobre series centradas por celda, la fraccion local NO es la
global: tambien se mide, centrando cada componente por su celda, y se guarda en
`rho_local_emp`. Esa es la abscisa correcta de la curva local.

`s` es el campo geografico: la prediccion fuera de fold de `coords_elev+amb` sobre una faceta
real, que es una funcion de posicion y clima con la forma que tienen los datos. `gamma` se fija
cerca del R2 que `coords_elev+amb` saca de verdad, y eso se COMPRUEBA en vez de suponerse: si
el R2 de la linea base simulada se sale de `[R2_BASE_MIN, R2_BASE_MAX]`, el umbral estaria
calibrado en un regimen que el paper no habita y la corrida avisa. Como `s` es una prediccion
de la misma familia de modelos que luego forma la linea base, podria ser mas facil de reaprender
que una faceta real; por eso el barrido incluye una segunda faceta de forma, de otra familia y
con otra varianza local, como sensibilidad.

EL UMBRAL, como potencia y no como anecdota. `rho = 0` entra en el barrido, asi que sus draws
SON la distribucion nula del estimador bajo el protocolo completo, con su sesgo, que no tiene
por que ser cero. El corte es `media + 1,645 * sd` del nulo y no su percentil 95 empirico: con
decenas de draws el percentil es un solo estadistico de orden y se mueve con el ruido de Monte
Carlo, mientras que media y sd usan todos. La potencia de cada `rho` es la fraccion de draws
que pasan el corte, con su limite inferior de Clopper-Pearson al 95 %, y el umbral es el `rho`
mas chico cuyo limite inferior alcanza `POTENCIA_OBJETIVO`. Se guardan los exitos y el limite,
no solo el minimo observado: "10 de 10" con 10 draws tiene limite inferior 0,74 y no justifica
ningun umbral.

Salidas: `results/tables/calibracion_inyeccion.csv` (una fila por draw) y
`results/tables/calibracion_umbral.csv` (potencia y umbral por celda de diseno).

Uso:
    python scripts/173_calibracion_inyeccion.py [--draws-nulo 40] [--draws-alt 20]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import beta

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from biodiv import bloques as BQ                                            # noqa: E402
from biodiv import cv as CV                                                 # noqa: E402

DERIVED = RAIZ / "data" / "derived"
SALIDA = RAIZ / "results" / "tables" / "calibracion_inyeccion.csv"
SALIDA_UMBRAL = RAIZ / "results" / "tables" / "calibracion_umbral.csv"

#: Los rho del barrido. El 0 no es decorativo: es la distribucion nula del estimador.
RHOS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]

#: Potencia pedida, fijada ANTES de correr. El umbral es el rho mas chico que la alcanza con
#: su limite inferior, no con su estimacion puntual.
POTENCIA_OBJETIVO = 0.80

#: Fuga tolerada de la senal hacia la linea base. Por encima, el umbral sigue siendo valido
#: como cota conservadora pero deja de acotar un efecto exclusivo de la reflectancia.
TOLERANCIA_FUGA = 0.01

#: Regimen en el que vive la linea base del paper: `coords_elev+amb` saca 0,23-0,25 global.
#: Si la simulacion se sale de aqui, el umbral esta calibrado en otro sitio.
R2_BASE_MIN, R2_BASE_MAX = 0.15, 0.35

#: Y el regimen LOCAL, que es donde la simulacion se parece menos a los datos: en la corrida
#: real `coords_elev+amb` saca una mediana de 0,062 dentro de celdas de 10 km. El campo
#: geografico simulado es una prediccion suave, asi que dentro de una celda apenas varia y su
#: R2 local se va a ~0. Se comprueba y se declara en vez de callarlo: si queda fuera, el umbral
#: LOCAL esta calibrado contra una linea base sin habilidad local, y para citarlo como cota hay
#: que agregarle al campo una componente con estructura dentro de celda.
R2_BASE_LOCAL_MIN, R2_BASE_LOCAL_MAX = 0.02, 0.12

SIN, CON = "coords_elev+amb", "coords_elev+amb+gm"

M170 = BQ.importar_script("m170", RAIZ / "scripts" / "170_escala_local.py")
M172 = BQ.importar_script("m172", RAIZ / "scripts" / "172_escalera_por_red.py")
M = M170.M


@dataclass(frozen=True)
class Muestra:
    """Los arreglos que viajan juntos durante todo el barrido, sobre la muestra final.

    `inv` son los indices de celda ya reindexados, asi que el numero de celdas sale de el y no
    hace falta pasarlo aparte --- pasarlo era la ocasion de pasar el de otro estrato, que
    corromperia el centrado en silencio en vez de fallar.
    """
    Xs: np.ndarray          # linea base: coords_elev + clima + topografia + area
    Xc: np.ndarray          # la misma, con reflectancia
    bl: np.ndarray          # bloque de validacion cruzada
    inv: np.ndarray         # celda local, reindexada a [0, n_celdas)


class Senal(NamedTuple):
    """La senal inyectada y sus dos diagnosticos. Tupla con nombres y no de tres posiciones:
    `fuga` y `techo` deciden si el umbral se puede citar, y sacarlos por indice invita a
    cambiarlos de sitio."""
    u: np.ndarray
    fuga_r2: float
    techo_r2: float


class Diseno(NamedTuple):
    """Una celda del barrido. Con nombres porque `draws_nulo` y `draws_alt` como positivos de
    dos letras se intercambian sin que nada se queje, y cambiarlos da 20 draws al nulo y 40 a
    las alternativas, que es lo contrario de lo que el umbral necesita."""
    particion: int
    forma: str
    draws_nulo: int
    draws_alt: int


def z(v: np.ndarray) -> np.ndarray:
    """Centra y escala a varianza 1. Sin esto las fracciones de varianza no son las pedidas."""
    s = float(np.std(v))
    assert s > 0, "serie constante"
    return (v - float(np.mean(v))) / s


def ortogonal(v: np.ndarray, *contra: np.ndarray) -> np.ndarray:
    """`v` sin su proyeccion sobre cada serie de `contra`, estandarizado al final.

    Gram-Schmidt a mano y no `np.linalg.lstsq` porque las series de `contra` ya llegan
    ortogonales entre si, asi que una pasada basta y el resultado es exacto.
    """
    out = np.asarray(v, float) - float(np.mean(v))
    for c in contra:
        out = out - c * (float(out @ c) / float(c @ c))
    return z(out)


def pc1(X: np.ndarray) -> np.ndarray:
    """Primera componente principal, sobre columnas estandarizadas."""
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    return Z @ Vt[0]


def r2_local(yc: np.ndarray, p: np.ndarray, inv: np.ndarray) -> float:
    """R2 dentro de celda, con la observacion ya centrada por el llamante.

    El centrado viene de `biodiv.bloques`, el mismo que usa `scripts/172`: una curva de
    calibracion que midiera un centrado distinto del real no calibraria nada.
    """
    pc = BQ.centrar(p, inv)
    den = float((yc ** 2).sum())
    return float("nan") if den <= 0 else float(1 - ((pc - yc) ** 2).sum() / den)


def clopper_pearson_inf(k: int, n: int, alfa: float = 0.05) -> float:
    """Limite inferior exacto de una proporcion. k = 0 da 0 y k = n da alfa^(1/n)."""
    return 0.0 if k == 0 else float(beta.ppf(alfa, k, n - k + 1))


def base_geografica(Xs: np.ndarray, lon: np.ndarray, lat: np.ndarray,
                    grado: int) -> np.ndarray:
    """La linea base como SPAN lineal: sus columnas mas un polinomio en lon/lat.

    El polinomio esta para que "la geografia" no sea solo lon y lat crudas: una superficie de
    grado 3 ya absorbe el gradiente latitudinal, la curvatura norte-sur y las interacciones
    con la longitud, que es lo que una funcion suave de la posicion puede expresar. Quedan dos
    columnas linealmente dependientes --- lon y lat ya estan en `Xs` ---, y eso es inofensivo:
    `lstsq` resuelve por SVD y la proyeccion sobre el span es unica. Podarlas moveria el
    residuo en los ultimos digitos sin ganar nada.
    """
    cols = [Xs, np.ones((len(Xs), 1))]
    for i in range(grado + 1):
        for j in range(grado + 1 - i):
            if i + j > 0:
                cols.append((lon ** i * lat ** j).reshape(-1, 1))
    return np.hstack(cols)


def senal_pura(comp: np.ndarray, B: np.ndarray) -> np.ndarray:
    """`comp` menos su PROYECCION sobre el span lineal de la linea base.

    Una proyeccion exacta y nada mas. No depende de ninguna particion --- no hay folds aqui ---,
    asi que se construye UNA vez.

    POR QUE NO SE LE QUITA TAMBIEN LA PARTE SUAVE NO LINEAL, que era el diseno anterior. Se
    probo restarle un bosque ajustado EN MUESTRA sobre las mismas columnas, para bajar la fuga
    no lineal. No funciona: cualquier ajuste hecho sobre los mismos datos deja anti-estructura,
    y el bosque la deja mas suave pero la deja. Medido sobre la muestra que de verdad se evalua
    (1.443 parcelas en celdas de 10 km, 186 bloques), fuga y techo por particion:

        construccion                     particion 0        particion 1        particion 2
        proyeccion grado 3            +0,032 / +0,488    +0,105 / +0,618    +0,112 / +0,623
        proyeccion + bosque hoja 250  -0,012 / +0,482    +0,105 / +0,606    +0,091 / +0,608
        proyeccion + bosque hoja 120  -0,032 / +0,395    +0,079 / +0,592    +0,068 / +0,591
        proyeccion + bosque hoja  60  -0,079 / +0,193    -0,036 / +0,535    -0,037 / +0,521
        proyeccion + bosque hoja  30  -0,159 / +0,051    -0,066 / +0,509    -0,102 / +0,483
        proyeccion grado 5            -0,258 / +0,096    -0,051 / +0,596    -0,044 / +0,539

    Dos cosas se leen ahi. La fuga se vuelve NEGATIVA en cuanto se ajusta algo en muestra, y
    mas negativa cuanto mas flexible el ajuste --- y una fuga negativa significa que al
    inyectar la senal la linea base MISPREDICE, su R2 baja, y el incremento del sensor se ve
    mas facil de lo que se veria: el umbral queda optimista, que es el unico error que un
    limite superior no puede permitirse. Y el techo se desploma con ella: con hoja 30 la
    particion 0 solo recuperaba el 5 % de la senal incluso CON reflectancia, asi que la curva
    medida ahi no separaba perdida del protocolo de senal que ningun modelo podia recuperar.

    La proyeccion de grado 3 es la unica fila con fuga positiva en las tres particiones y techo
    estable. Positiva es la direccion declarable: la linea base recupera entre el 3 y el 11 %
    de la senal por via no lineal, eso ATENUA el incremento, y el umbral sale conservador.

    El grado tampoco se sube: con 5 vuelve la anti-estructura, porque 65 columnas sobre 1.443
    filas ya es ajustar en muestra por otra via.
    """
    coef, *_ = np.linalg.lstsq(B, np.asarray(comp, float), rcond=None)
    return z(np.asarray(comp, float) - B @ coef)


def fuga_y_techo(u: np.ndarray, m: Muestra, folds, jobs: int) -> tuple[float, float]:
    """Cuanto recupera de la senal la linea base, y cuanto con reflectancia.

    `fuga` dice si el umbral se puede citar como cota de un efecto exclusivo de la reflectancia
    y en que direccion falla si no. `techo` dice cuanto de la senal pura alcanza un modelo con
    estas bandas: no es 1, asi que la atenuacion que mide este script tiene dos partes --- lo
    que ningun modelo podria recuperar, y lo que pierden el bosque y la validacion cruzada.
    """
    fuga = M.oof(m.Xs, u, m.bl, folds(), jobs, "bloques")
    techo = M.oof(m.Xc, u, m.bl, folds(), jobs, "bloques")
    assert np.isfinite(fuga).all() and np.isfinite(techo).all(), "el OOF dejo huecos"
    return M.r2(u, fuga), M.r2(u, techo)


def folds_de(pt: int):
    """Un generador NUEVO con la MISMA clave en cada llamada.

    `M.oof` lo usa solo para repartir bloques en folds, asi que todas las llamadas de una
    particion comparten reparto --- que es lo que hace comparable la medicion dentro de ella.
    """
    return lambda: M.semilla(f"particion|{pt}", 0)


def una_celda(m: Muestra, senal: Senal, y_forma: np.ndarray, dis: Diseno,
              rhos: list[float], gamma: float, jobs: int) -> list[dict]:
    """Un barrido completo de rho para una particion y una faceta de forma."""
    folds = folds_de(dis.particion)
    s = z(M.oof(m.Xs, y_forma, m.bl, folds(), jobs, "bloques"))
    # Ortogonalizar la senal CONTRA el campo, no al reves: el campo es el que tiene que
    # conservar su forma geografica, porque de el sale el regimen de la linea base. `fuga` y
    # `techo` se midieron sobre la senal ANTES de esto, que es lo que `u_bruto` deja a la vista.
    u_bruto = senal.u
    u = ortogonal(u_bruto, s)

    sc, uc = BQ.centrar(s, m.inv), BQ.centrar(u, m.inv)
    var_sc, var_uc = float(np.var(sc)), float(np.var(uc))
    filas = []
    for rho in rhos:
        n_draws = dis.draws_nulo if rho == 0 else dis.draws_alt
        for draw in range(n_draws):
            rng = M.semilla(f"ruido|{dis.particion}|{dis.forma}|{rho:g}", draw)
            e = ortogonal(rng.normal(size=len(s)), s, u)
            cs, cu, ce = np.sqrt(gamma), np.sqrt(rho), np.sqrt(1.0 - gamma - rho)
            y = cs * s + cu * u + ce * e
            p_sin = M.oof(m.Xs, y, m.bl, folds(), jobs, "bloques")
            p_con = M.oof(m.Xc, y, m.bl, folds(), jobs, "bloques")
            assert np.isfinite(p_sin).all() and np.isfinite(p_con).all()

            # Fracciones EMPIRICAS, global y local. Localmente cada componente se centra por
            # su celda antes de medir, porque el R2 local vive sobre series centradas, y la
            # fraccion local NO es la global.
            ecc, ycc = BQ.centrar(e, m.inv), BQ.centrar(y, m.inv)
            var_y, var_ycc = float(np.var(y)), float(np.var(ycc))
            fila = dict(
                particion=dis.particion, forma=dis.forma, rho=rho, draw=draw, n=len(y),
                rho_emp=(cu ** 2) / var_y,
                rho_local_emp=(cu ** 2) * var_uc / var_ycc,
                gamma_emp=(cs ** 2) / var_y,
                gamma_local_emp=(cs ** 2) * var_sc / var_ycc,
                ruido_local_emp=(ce ** 2) * float(np.var(ecc)) / var_ycc,
                fuga_r2=senal.fuga_r2, techo_r2=senal.techo_r2,
                R2_sin=M.r2(y, p_sin), R2_con=M.r2(y, p_con),
                R2_sin_local=r2_local(ycc, p_sin, m.inv),
                R2_con_local=r2_local(ycc, p_con, m.inv))
            fila["delta_global"] = fila["R2_con"] - fila["R2_sin"]
            fila["delta_local"] = fila["R2_con_local"] - fila["R2_sin_local"]
            fila["base_en_rango"] = bool(R2_BASE_MIN <= fila["R2_sin"] <= R2_BASE_MAX)
            fila["base_local_en_rango"] = bool(
                R2_BASE_LOCAL_MIN <= fila["R2_sin_local"] <= R2_BASE_LOCAL_MAX)
            filas.append(fila)
    return filas


def resumen(t: pd.DataFrame, col: str, escala: str,
            objetivo: float = POTENCIA_OBJETIVO) -> pd.DataFrame:
    """Potencia por rho contra el nulo de su propia celda de diseno, y el umbral.

    El corte es `media + 1,645 * sd` del nulo y no su percentil 95 empirico: con decenas de
    draws el percentil es un solo estadistico de orden y se mueve con el ruido de Monte Carlo,
    mientras que media y sd usan todos. La potencia lleva su limite inferior de
    Clopper-Pearson, porque "10 de 10" con 10 draws tiene limite 0,74 y no justifica un umbral.
    """
    out = []
    for (pt, forma), g in t.groupby(["particion", "forma"]):
        nulo = g.loc[g.rho == 0, col].dropna().to_numpy()
        if len(nulo) < 2:
            continue
        corte = float(nulo.mean() + 1.645 * nulo.std(ddof=1))
        for rho, h in g.groupby("rho"):
            v = h[col].dropna().to_numpy()
            n = len(v)
            k = int((v > corte).sum())
            out.append(dict(particion=pt, forma=forma, escala=escala, rho=float(rho),
                            n_draws=n, exitos=k, potencia=k / n if n else np.nan,
                            potencia_inf=clopper_pearson_inf(k, n) if n else np.nan,
                            corte_nulo=corte, nulo_media=float(nulo.mean()),
                            nulo_sd=float(nulo.std(ddof=1)),
                            delta_medio=float(np.mean(v)) if n else np.nan,
                            delta_sd=float(np.std(v, ddof=1)) if n > 1 else np.nan,
                            rho_emp_medio=float(h.rho_emp.mean()),
                            rho_local_emp_medio=float(h.rho_local_emp.mean()),
                            fuga_r2=float(h.fuga_r2.iloc[0]),
                            techo_r2=float(h.techo_r2.iloc[0])))
    r = pd.DataFrame(out)
    if r.empty:
        return r
    r["objetivo"] = objetivo
    r["alcanza_objetivo"] = (r.rho > 0) & (r.potencia_inf >= objetivo)
    r["fuga_tolerada"] = r.fuga_r2.abs() <= TOLERANCIA_FUGA
    r["umbral_conservador"] = r.fuga_r2 > TOLERANCIA_FUGA
    return r


def plan_de_disenos(a) -> list[Diseno]:
    """La celda principal con los draws completos, y las de sensibilidad con pocos.

    Sensibilidad en dos direcciones distintas: otras particiones dicen si el reparto de folds
    decide algo, y otra faceta de forma dice si el campo geografico lo decide. La principal es
    la unica con draws suficientes para un umbral.
    """
    plan = [Diseno(0, a.formas[0], a.draws_nulo, a.draws_alt)]
    plan += [Diseno(pt, a.formas[0], a.draws_sens, a.draws_sens)
             for pt in range(1, a.particiones)]
    plan += [Diseno(0, f, a.draws_sens, a.draws_sens) for f in a.formas[1:]]
    return plan


def cargar(a) -> tuple[Muestra, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Datos, mascara final y celdas locales. Devuelve la muestra ya recortada una sola vez.

    El recorte va en UN paso (`sel = idx[gr]`) y no en dos: con dos, `Xs` significaba "filas
    finitas" en una mitad de la funcion y "filas finitas en celdas grandes" en la otra, y
    cualquier linea insertada en medio tomaba la poblacion equivocada sin que nada lo marcara.
    """
    d, pred = M.datos()
    tam = pd.read_parquet(DERIVED / "plots_unified.parquet",
                          columns=["PlotObservationID", "PlotSize_m2"])
    d = d.merge(tam, on="PlotObservationID", how="left")
    # El assert que `scripts/170` y `172` ya tenian y aqui faltaba: `log_area` es columna de
    # los dos conjuntos, asi que una parcela sin area salia en silencio de la mascara `ok` y
    # el umbral quedaba calibrado sobre un pool distinto del que se imprime.
    assert d.PlotSize_m2.notna().all(), "hay parcelas sin area"
    d["log_area"] = np.log10(d.PlotSize_m2.to_numpy(float))

    xy = d[["X_m", "Y_m"]].to_numpy(float)
    bloque = CV.add_block_key(d, M.BLOQUE_M / 1000.0, xcol="X_m", ycol="Y_m").to_numpy()
    cj = M170.conjuntos(pred)
    gm_cols = [c for c in pred if c.startswith("gm_")]
    assert gm_cols, "faltan las columnas del geomediano"
    Xs_t, Xc_t = d[cj[SIN]].to_numpy(float), d[cj[CON]].to_numpy(float)
    gm_t = d[gm_cols].to_numpy(float)

    ok = np.isfinite(Xs_t).all(1) & np.isfinite(Xc_t).all(1) & np.isfinite(gm_t).all(1)
    for f in a.formas:
        ok &= np.isfinite(d[f]).to_numpy()
    idx = np.flatnonzero(ok)

    # Todo se evalua sobre las parcelas de celdas grandes, la fila global incluida, para que el
    # umbral global y el local hablen de la misma muestra.
    cel = M170.celdas(xy[idx], a.radio * 1000.0)
    gr = M172.celdas_grandes(cel)
    assert gr.sum() >= M170.MIN_TEST, "muy pocas parcelas en celdas grandes"
    sel = idx[gr]
    m = Muestra(Xs=Xs_t[sel], Xc=Xc_t[sel], bl=bloque[sel], inv=BQ.reindexar(cel[gr]))
    respuestas = {f: d[f].to_numpy(float)[sel] for f in a.formas}
    print(f"pool {len(idx)} parcelas, {len(sel)} en celdas de {a.radio:g} km con "
          f">={M170.MIN_CELDA}, {a.particiones} particiones, {a.jobs} jobs")
    return m, respuestas, pc1(gm_t[sel]), sel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws-nulo", type=int, default=40)
    ap.add_argument("--draws-alt", type=int, default=20)
    ap.add_argument("--draws-sens", type=int, default=8)
    ap.add_argument("--particiones", type=int, default=3)
    ap.add_argument("--formas", nargs="+",
                    default=["hill_q0_unified", "lcbd_count_sorensen"])
    ap.add_argument("--gamma", type=float, default=0.30)
    ap.add_argument("--grado", type=int, default=3)
    ap.add_argument("--radio", type=float, default=10.0)
    ap.add_argument("--rhos", type=float, nargs="+", default=RHOS)
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--salida", type=Path, default=SALIDA)
    ap.add_argument("--salida-umbral", type=Path, default=SALIDA_UMBRAL)
    a = ap.parse_args()
    if a.jobs == 0:
        a.jobs = max(1, (os.cpu_count() or 2) - 1)
    assert 0.0 in a.rhos, "sin rho = 0 no hay distribucion nula y no hay umbral"
    assert max(a.rhos) + a.gamma <= 1.0, "gamma + rho pasa de 1: no queda varianza para ruido"

    m, respuestas, comp, sel = cargar(a)
    d, _ = M.datos()
    B = base_geografica(m.Xs, d.lon.to_numpy(float)[sel], d.lat.to_numpy(float)[sel], a.grado)

    u = senal_pura(comp, B)
    senales = {}
    for pt in range(a.particiones):
        fuga, techo = fuga_y_techo(u, m, folds_de(pt), a.jobs)
        senales[pt] = Senal(u=u, fuga_r2=fuga, techo_r2=techo)
        marca = "" if abs(fuga) <= TOLERANCIA_FUGA else "  <-- pasa la tolerancia"
        print(f"  particion {pt}: base de {B.shape[1]} columnas, fuga {fuga:+.4f}{marca}, "
              f"techo con reflectancia {techo:+.4f}")

    filas, t0 = [], time.time()
    for dis in plan_de_disenos(a):
        filas += una_celda(m, senales[dis.particion], respuestas[dis.forma], dis,
                           a.rhos, a.gamma, a.jobs)
        print(f"  particion {dis.particion}, forma {dis.forma:22s} "
              f"{time.time() - t0:6.0f} s")

    t = pd.DataFrame(filas)
    t["gamma"] = a.gamma
    t["radio_km"] = a.radio
    t["grado"] = a.grado
    # La procedencia nombra el mecanismo que CORRE y los dos parametros que definen la senal.
    # Antes decia "residuo OOF doble ... en la misma particion que evalua", que es el diseno
    # que se midio y se descarto, y ni el grado ni la hoja aparecian en ninguna salida: dos
    # corridas con senales distintas eran indistinguibles.
    t["procedencia"] = (
        f"scripts/173_calibracion_inyeccion.py, gamma={a.gamma}, bloques de "
        f"{M.BLOQUE_M / 1000:g} km, celdas de {a.radio:g} km, senal = PC1 del geomediano menos "
        f"su proyeccion sobre el span de la linea base (grado={a.grado})")
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.salida, index=False)

    umbrales = pd.concat([resumen(t, col, esc) for col, esc in
                          [("delta_global", "global"), ("delta_local", f"{a.radio:g} km")]],
                         ignore_index=True)
    umbrales.to_csv(a.salida_umbral, index=False)
    print(f"\n-> {a.salida}\n-> {a.salida_umbral}\n")
    informe(t, umbrales, a)


def informe(t: pd.DataFrame, umbrales: pd.DataFrame, a) -> None:
    """Los tres bloques que se leen en consola.

    Solo miran `t` y `umbrales`, asi que la cabecera de cualquier corrida vieja se puede
    reimprimir desde los dos CSV sin ajustar un solo bosque.
    """
    fuera = int((~t.base_en_rango).sum())
    fuera_loc = int((~t.base_local_en_rango).sum())
    print(f"LINEA BASE: R2 medio {t.R2_sin.mean():.3f} global "
          f"({fuera} de {len(t)} draws fuera de [{R2_BASE_MIN}, {R2_BASE_MAX}]), "
          f"{t.R2_sin_local.mean():.3f} local "
          f"({fuera_loc} fuera de [{R2_BASE_LOCAL_MIN}, {R2_BASE_LOCAL_MAX}])")
    if fuera:
        print("  el umbral GLOBAL queda calibrado en un regimen que el paper puede no habitar")
    if fuera_loc:
        print("  el umbral LOCAL se calibra contra una linea base sin habilidad dentro de "
              "celda: sirve como cota conservadora, no como cota del regimen real")

    print(f"\nCURVA DE CALIBRACION, celda principal (particion 0, forma {a.formas[0]})")
    pr = umbrales[(umbrales.particion == 0) & (umbrales.forma == a.formas[0])]
    for esc in pr.escala.unique():
        g = pr[pr.escala == esc].sort_values("rho")
        print(f"\n  escala {esc}")
        print(g[["rho", "rho_emp_medio", "rho_local_emp_medio", "delta_medio", "delta_sd",
                 "exitos", "n_draws", "potencia_inf"]].round(4).to_string(index=False))
        sup = g[g.alcanza_objetivo]
        print(f"    corte del nulo {float(g.corte_nulo.iloc[0]):+.4f}; umbral con potencia "
              f">= {POTENCIA_OBJETIVO:g}: "
              + (f"rho = {sup.rho.min():g}" if len(sup)
                 else f"ninguno de los rho probados (max {max(a.rhos):g})"))
        pos = g[g.rho > 0]
        if len(pos):
            # La abscisa de la curva LOCAL es `rho_local_emp_medio` y no `rho_emp_medio`: el R2
            # local va sobre series centradas por celda, asi que la fraccion que sobrevive al
            # centrado es otra --- 0,092 donde el nominal vale 0,100 --- y emparejarlas mal
            # subestima la pendiente local en un 10 %. Lo dice el docstring de este archivo
            # treinta lineas mas arriba y este bucle lo contradecia.
            ab = pos.rho_emp_medio if esc == "global" else pos.rho_local_emp_medio
            pend = float((ab * pos.delta_medio).sum() / (ab ** 2).sum())
            # El delta observado NO se escribe aqui: depende de la faceta y de la escala y vive
            # en `escala_por_red.csv`. `scripts/176_atenuacion.py` hace el cruce y publica el
            # rho implicado en un CSV. Una version anterior dividia un `0,017` escrito a mano
            # por las dos pendientes, asi que imprimia rho = 0,040 a 10 km donde el valor es
            # 0,029: un 40 % de error en el unico numero que el lector del log se lleva.
            print(f"    atenuacion: pendiente {pend:.3f} contra {ab.name}; el rho implicado "
                  f"por el incremento observado lo publica scripts/176_atenuacion.py")

    print("\nSENSIBILIDAD (delta medio por rho, para ver si la celda principal es tipica)")
    print(umbrales.pivot_table(index=["particion", "forma"], columns=["escala", "rho"],
                               values="delta_medio").round(4).to_string())


if __name__ == "__main__":
    main()
