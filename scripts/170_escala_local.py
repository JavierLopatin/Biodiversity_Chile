#!/usr/bin/env python3
"""La escalera anidada de predictores, medida a escala global Y dentro de vecindarios.

Dos preguntas en una corrida, porque comparten el OOF y separarlas duplicaria el computo.

PRIMERA: la escalera anidada (pregunta del autor, 2026-10-18). Si el clima a gran escala es
casi una funcion de la posicion --- y lo es: ubica una parcela a 20 km, contra 138 km de la
reflectancia --- entonces quizas no merece estar en la historia del paper. Los conjuntos
`coords_elev`, `coords_elev+amb`, `coords_elev+amb+gm` y `coords_elev+gm` estan anidados, asi
que cada diferencia aisla el bloque que se agrego: lo que el clima aporta SOBRE la posicion, lo
que el sensor aporta sobre las dos, y si el clima es redundante una vez puesto el sensor. Las
comparaciones que el manuscrito reporta hoy son de SUSTITUCION --- `ambiental` no lleva lon/lat
--- y una sustitucion no contesta si un bloque aporta.

SEGUNDA: la escala a la que aporta cada bloque.

LA HIPOTESIS, del autor (2026-10-18). Las coordenadas predicen la macroecologia --- los
gradientes de miles de kilometros. La reflectancia y la topografia podrian predecir el detalle
local que las coordenadas no pueden ver por construccion: ladera norte contra ladera sur,
quebrada contra filo, fondo de valle contra ladera. Si eso es cierto, el margen medido contra
la media GLOBAL subestima el aporte, porque un R2 global esta dominado por la varianza regional.

POR QUE LA PRUEBA ES HONESTA Y NO UN TRUCO. Una funcion suave de la posicion predice
practicamente lo mismo para dos parcelas separadas por 500 m, asi que su R2 DENTRO de una celda
chica colapsa a cero por construccion --- y eso vale como control: si `coords_elev` saca un R2
local apreciable, hay un error en el centrado y no un hallazgo. La topografia y la reflectancia
si varian parcela a parcela. Y con bloques de 20 km, los vecinos de una parcela de test caen en
el MISMO bloque excluido, asi que el modelo nunca vio ninguna parcela de ese vecindario:
predecir el contraste interno es extrapolacion, no interpolacion.

QUE SE MIDE. Para cada conjunto de predictores, el OOF bajo bloques de 20 km, y despues el R2
calculado de dos maneras sobre las MISMAS predicciones:

    global   contra la media del pool             (lo que reporta el manuscrito)
    local    contra la media de la celda de lado r, centrando observado Y predicho

Las celdas son DISJUNTAS, no bolas solapadas: con vecindarios solapados la descomposicion de la
varianza deja de ser una particion y el R2 agrupado no tiene una interpretacion limpia. Es el
mismo idioma que el centrado por banda de latitud que ya usa el manuscrito, a grano mas fino.

LO QUE YA SE SABE ANTES DE CORRER, y que decide como se lee el resultado: la varianza local
esta concentrada en las facetas de riqueza (11-23 % dentro de 1 km) y es casi nula en los ejes
de ordenacion (0,7-3,8 %), que son justamente los que ganan margen sobre el clima. Asi que la
hipotesis se juega en la riqueza: tiene detalle local, y el margen global sobre clima es +0,005.
O la reflectancia no lo ve, o la metrica global lo esconde.

Salida: `results/tables/escala_local.csv`.

Uso:
    python scripts/170_escala_local.py [--draws 3] [--radios 1 2 5 10] [--jobs 0]
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from biodiv import facetas_paper as FP                                      # noqa: E402

DERIVED = RAIZ / "data" / "derived"
SALIDA = RAIZ / "results" / "tables" / "escala_local.csv"
MIN_CELDA = 3          # parcelas por celda; con 2 el "centrado" es un reflejo y el R2 es -inf
MIN_TEST = 60          # parcelas centradas por combinacion, para no reportar ruido


def _importar_155():
    ruta = RAIZ / "scripts" / "155_optimismo_por_densidad.py"
    spec = importlib.util.spec_from_file_location("dens155", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _importar_155()


def conjuntos(pred: list[str]) -> dict[str, list[str]]:
    """Cuatro conjuntos anidados, para separar topografia de reflectancia.

    El nulo es `coords_elev` y no `coords`, porque la elevacion es parte de la posicion y
    dejarla fuera regalaria al bloque topografico un gradiente que es geografico.
    """
    gm = [c for c in pred if c.startswith("gm_")]
    tp = [c for c in pred if not c.startswith(("gm_", "clim_")) and c != "elevation"]
    base = ["lon", "lat", "elevation"]
    area = ["log_area"]
    assert gm and tp, (len(gm), len(tp))
    assert "northness" in tp and "tpi" in tp, "faltan los predictores de ladera y de posicion topografica"
    cl = [c for c in pred if c.startswith("clim_")]
    assert cl, "faltan las columnas de clima"
    return {
        # El area va tambien en la base (2026-11-20): sin ella, todo incremento sobre
        # `coords_elev` mezclaba el bloque agregado con la correccion por tamano de parcela.
        "coords_elev": base + area,
        "coords_elev+topo": base + tp + area,
        "coords_elev+gm": base + gm + area,
        "coords_elev+topo+gm": base + tp + gm + area,
        # Los dos ultimos son los del manuscrito: el margen que el paper reporta se mide
        # SOBRE CLIMA, asi que sin estos dos no se puede decir si el aporte local sobrevive
        # al clima --- que es la unica version de la hipotesis que cambia una conclusion.
        "ambiental": cl + tp + area,
        "amb+lsat": cl + tp + gm + area,
        # LA ESCALERA ANIDADA. Los conjuntos de arriba responden "que pasa si reemplazo la
        # posicion por el ambiente", que es una pregunta de sustitucion. Estos dos responden
        # la de APORTE, que es la que decide si el clima merece estar en la historia:
        #     coords_elev+amb    menos coords_elev     -> que agrega el clima sobre la posicion
        #     coords_elev+amb+gm menos coords_elev+amb -> que agrega el sensor sobre las dos
        #     coords_elev+amb+gm menos coords_elev+gm  -> si el clima es redundante dado el sensor
        # Anidados de verdad: cada uno contiene al anterior, asi que la diferencia es el
        # bloque que se agrego y nada mas.
        "coords_elev+amb": base + cl + tp + area,
        "coords_elev+amb+gm": base + cl + tp + gm + area,
    }


def celdas(xy: np.ndarray, lado_m: float) -> np.ndarray:
    """Identificador de celda disjunta de lado `lado_m`, sobre la grilla proyectada."""
    i = np.floor(xy[:, 0] / lado_m).astype(np.int64)
    j = np.floor(xy[:, 1] / lado_m).astype(np.int64)
    return i * 1_000_000 + j


def r2_local(y: np.ndarray, p: np.ndarray, cel: np.ndarray) -> tuple[float, int, int]:
    """R2 dentro de celda: observado y predicho centrados por su propia celda.

    Se descartan las celdas con menos de MIN_CELDA parcelas. Centrar DOS series por la misma
    celda quita de las dos cualquier nivel regional comun, asi que lo que queda es el orden
    interno --- que es lo que la hipotesis afirma.
    """
    ok = np.isfinite(y) & np.isfinite(p)
    y, p, cel = y[ok], p[ok], cel[ok]
    u, inv, cnt = np.unique(cel, return_inverse=True, return_counts=True)
    usable = cnt[inv] >= MIN_CELDA
    if usable.sum() < MIN_TEST:
        return np.nan, int(usable.sum()), int((cnt >= MIN_CELDA).sum())
    y, p, inv = y[usable], p[usable], inv[usable]
    # Reindexar: tras filtrar, `inv` sigue apuntando a las celdas ORIGINALES, asi que las
    # que quedaron vacias dan 0 en el bincount y un 0/0. Las posiciones NaN no se indexan
    # nunca --- el resultado era correcto --- pero un 0/0 en el log invita a desconfiar de
    # la tabla, y esa duda cuesta mas que la linea.
    inv = np.unique(inv, return_inverse=True)[1]
    my = np.bincount(inv, weights=y) / np.bincount(inv)
    mp = np.bincount(inv, weights=p) / np.bincount(inv)
    yc, pc = y - my[inv], p - mp[inv]
    ss = float((yc ** 2).sum())
    if ss <= 0:
        return np.nan, int(len(y)), int((cnt >= MIN_CELDA).sum())
    return float(1 - ((yc - pc) ** 2).sum() / ss), int(len(y)), int((cnt >= MIN_CELDA).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--radios", type=float, nargs="+", default=[1, 2, 5, 10])
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--facetas", type=int, default=0)
    # `--conjuntos` corre un subconjunto de columnas sin cambiar el pool: la mascara `finito`
    # se sigue calculando sobre los OCHO conjuntos, asi que las filas que salen de aqui son
    # comparables con las que ya estan en el CSV y se pueden concatenar. `--salida` evita
    # pisar la tabla completa mientras se agregan columnas.
    ap.add_argument("--conjuntos", nargs="+", default=None)
    ap.add_argument("--salida", type=Path, default=SALIDA)
    a = ap.parse_args()
    if a.jobs == 0:
        a.jobs = max(1, (os.cpu_count() or 2) - 1)

    d, pred = M.datos()
    tam = pd.read_parquet(DERIVED / "plots_unified.parquet")[
        ["PlotObservationID", "PlotSize_m2"]]
    d = d.merge(tam, on="PlotObservationID", how="left")
    assert d.PlotSize_m2.notna().all(), "hay parcelas sin area"
    d["log_area"] = np.log10(d.PlotSize_m2.to_numpy(float))

    xy = d[["X_m", "Y_m"]].to_numpy(float)
    d["bloque"] = (np.floor(xy[:, 0] / M.BLOQUE_M).astype(int).astype(str) + "_" +
                   np.floor(xy[:, 1] / M.BLOQUE_M).astype(int).astype(str))

    cj = conjuntos(pred)
    hay = [f for f in FP.ORDEN if f in d.columns]
    if a.facetas:
        hay = hay[:a.facetas]
    X = {k: d[v].to_numpy(float) for k, v in cj.items()}
    finito = np.ones(len(d), bool)
    for v in X.values():
        finito &= np.isfinite(v).all(1)

    if a.conjuntos:
        falta = [k for k in a.conjuntos if k not in cj]
        assert not falta, f"conjuntos inexistentes: {falta}"
        cj = {k: v for k, v in cj.items() if k in a.conjuntos}

    print(f"pool {len(d)} parcelas, {len(hay)} respuestas, {a.draws} draws, {a.jobs} jobs")
    for k, v in cj.items():
        print(f"  {k:22s} {len(v):3d} predictores")
    for r in a.radios:
        c = celdas(xy, r * 1000.0)
        _, cnt = np.unique(c, return_counts=True)
        print(f"  celdas de {r:>4.0f} km: {len(cnt):5d}, con >={MIN_CELDA} parcelas "
              f"{int((cnt >= MIN_CELDA).sum()):5d}, parcelas usables "
              f"{int(cnt[cnt >= MIN_CELDA].sum()):5d}")

    filas, t0 = [], time.time()
    for i, fac in enumerate(hay, 1):
        ok = finito & np.isfinite(d[fac]).to_numpy()
        idx = np.flatnonzero(ok)
        y = d[fac].to_numpy(float)[idx]
        bl = d.bloque.to_numpy()[idx]
        xyi = xy[idx]
        for draw in range(a.draws):
            for nom in cj:
                # Misma particion para los cuatro conjuntos: el generador va por (faceta,
                # draw), no por conjunto, asi que la diferencia entre columnas es el predictor.
                p = M.oof(X[nom][idx], y, bl, M.semilla(fac, draw), a.jobs, "bloques")
                g = np.isfinite(p)
                filas.append(dict(faceta=fac, conjunto=nom, draw=draw, escala="global",
                                  radio_km=np.nan, R2=M.r2(y[g], p[g]), n=int(g.sum()),
                                  n_celdas=np.nan))
                for r in a.radios:
                    v, n, nc = r2_local(y, p, celdas(xyi, r * 1000.0))
                    filas.append(dict(faceta=fac, conjunto=nom, draw=draw, escala="local",
                                      radio_km=r, R2=v, n=n, n_celdas=nc))
        pd.DataFrame(filas).to_csv(a.salida, index=False)
        print(f"  [{i}/{len(hay)}] {fac:24s} {time.time() - t0:6.0f} s")

    t = pd.DataFrame(filas)
    t["procedencia"] = (f"scripts/170_escala_local.py, {a.draws} draws, bloques de 20 km, "
                        f"celdas disjuntas, MIN_CELDA={MIN_CELDA}, MIN_TEST={MIN_TEST}")
    t.to_csv(a.salida, index=False)

    print(f"\n-> {a.salida}\n")
    piv = t.pivot_table(index="conjunto", columns=["escala", "radio_km"], values="R2",
                        aggfunc="median", dropna=False).reindex(list(cj))
    print("R2 MEDIANO ENTRE RESPUESTAS, por conjunto y escala")
    print(piv.round(3).to_string())
    print("\nNOTA: `ambiental` y `amb+lsat` NO llevan lon/lat --- son los conjuntos del")
    print("barrido global. El control de centrado sigue siendo `coords_elev`.")
    print("\nCONTROL: `coords_elev` debe dar R2 local cercano a 0 o negativo. Si sale alto,")
    print("el centrado esta mal y no hay nada que leer en el resto de la tabla.")


if __name__ == "__main__":
    main()
