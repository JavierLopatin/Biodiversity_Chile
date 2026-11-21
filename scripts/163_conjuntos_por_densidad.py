#!/usr/bin/env python3
"""El optimismo por densidad local, para los CINCO conjuntos de predictores del global.

POR QUE EXISTE. `scripts/155` mide la funcion del optimismo con dos conjuntos --- el nulo
geografico y el diseno completo --- y eso alcanza para la figura 2a, que es una sola curva por
dataset. El panel 2b pregunta otra cosa: si la inflacion es una propiedad del SENSOR o del
muestreo, y para contestarla hace falta la misma funcion medida con cada bloque de datos por
separado. Hasta ahora ese panel era solo sPlotOpen, no porque Chile no pudiera, sino porque
nadie lo habia corrido.

LAS DEFINICIONES SON LAS DEL GLOBAL, NO LAS DEL PAPER. Esta es la decision del script y hay
que leerla antes de comparar nada. `Biodiversity_Global/scripts/08_rf_nulos.py` define:

    coords       lon, lat
    coords_elev  lon, lat, elevacion
    ambiental    clima + topografia + log10(area)
    landsat      reflectancia + log10(area)
    amb+lsat     ambiental + landsat

Los disenos del paper chileno NO son esos. `RFG4c`, que el manuscrito llama "reflectancia
sola", lleva topografia; `B03c`, el nulo de ubicacion, es `coords_elev` y no `coords`; y el
area entra centrada por banda de latitud en vez de como log10. Mezclar las dos nomenclaturas en
un mismo panel seria comparar cosas con el mismo rotulo y distinto contenido, asi que aqui
mandan las globales: el panel 2b compara datasets, y para eso el rotulo tiene que significar lo
mismo a los dos lados. Los disenos del paper siguen vivos donde corresponde --- figuras 4 y 5,
que son resultados nacionales y no comparaciones entre escalas.

QUE SIGUE SIN UNIFICARSE, declarado y no escondido:

  - `landsat` global incluye LSP (fenologia) ademas del geomediano; aca es el geomediano con
    sus MADs e indices y nada mas. El paper chileno trata la LSP como una REPRESENTACION
    aparte (`RFG7c`), no como parte del bloque de reflectancia, y meterla aqui cambiaria el
    significado del bloque en el resto del manuscrito.
  - El global usa 500 arboles y aca son 300, que es el valor de toda la cadena chilena. Afecta
    la varianza del estimador, no su centro.
  - El global imputa NaN con la mediana del fold y agrega un indicador; aca la parcela con
    cualquier predictor faltante se cae. Con esta matriz eso no muerde: la cobertura es
    completa.
  - El global estratifica los folds por bioma y calcula el $R^2$ dentro de bioma x banda de
    10 grados; aca los bloques se reparten al azar y el $R^2$ va dentro del estrato de
    densidad, que es la unidad del analisis.

Todo lo demas es identico a `scripts/155` por construccion, porque se importa de ahi: la misma
matriz de predictores, los mismos cortes de densidad, el mismo bloque de 20 km, el mismo
generador por (faceta, draw) --- asi los dos protocolos ven el mismo sorteo de base --- y el
mismo minimo de 60 parcelas de test por celda.

Salida: `results/tables/optimismo_conjuntos.csv`.

Uso:
    python scripts/163_conjuntos_por_densidad.py [--draws 5] [--jobs 0] [--facetas 2]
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
from scipy.spatial import cKDTree

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from biodiv import facetas_paper as FP          # noqa: E402

DERIVED = RAIZ / "data" / "derived"
SALIDA = RAIZ / "results" / "tables" / "optimismo_conjuntos.csv"
MIN_TEST = 60


def _importar_155():
    ruta = RAIZ / "scripts" / "155_optimismo_por_densidad.py"
    spec = importlib.util.spec_from_file_location("dens155", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _importar_155()


def conjuntos(d: pd.DataFrame, pred: list[str]) -> dict[str, list[str]]:
    """Los cinco bloques, por prefijo de columna.

    `pred` viene de `155.datos()` y son 56 columnas: 15 de geomediano, 14 de clima y 27 de
    topografia. El area se agrega aqui porque `155` no la necesita --- sus dos conjuntos son
    el nulo geografico, que no la lleva, y el diseno completo, donde el paper la mete
    centrada por banda y no como log10.
    """
    gm = [c for c in pred if c.startswith("gm_")]
    cl = [c for c in pred if c.startswith("clim_")]
    tp = [c for c in pred if c not in set(gm) | set(cl)]
    assert len(gm) and len(cl) and len(tp), (len(gm), len(cl), len(tp))
    assert "elevation" in tp, "la elevacion tiene que estar en el bloque topografico"
    area = ["log_area"]
    return {
        "coords": ["lon", "lat"],
        "coords_elev": ["lon", "lat", "elevation"],
        "ambiental": cl + tp + area,
        "landsat": gm + area,
        "amb+lsat": cl + tp + gm + area,
        # El sexto conjunto NO esta en el barrido global y no entra en la figura 2b, que
        # compara datasets. Existe para una sola cosa: el incremento de la reflectancia
        # SOBRE LA UBICACION, medido en la misma forma que `amb+lsat` menos `ambiental` mide
        # el incremento sobre el clima. Sin el, el rango de margenes del manuscrito mezcla
        # dos preguntas --- contra que se compara, y si la reflectancia sustituye a la linea
        # base o se suma a ella --- y la comparacion entre lineas base no queda aislada.
        "coords_elev+lsat": ["lon", "lat", "elevation"] + gm + area,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--facetas", type=int, default=0,
                    help="corre solo las primeras N facetas; 0 = todas (prueba de humo)")
    a = ap.parse_args()
    if a.jobs == 0:
        a.jobs = max(1, (os.cpu_count() or 2) - 1)

    d, pred = M.datos()
    tam = (pd.read_parquet(DERIVED / "plots_unified.parquet")[
        ["PlotObservationID", "PlotSize_m2"]])
    d = d.merge(tam, on="PlotObservationID", how="left")
    assert d.PlotSize_m2.notna().all(), "hay parcelas sin area y el area entra en 4 de 5 bloques"
    d["log_area"] = np.log10(d.PlotSize_m2.to_numpy(float))

    xy = d[["X_m", "Y_m"]].to_numpy(float)
    d["vmc_km"] = cKDTree(xy).query(xy, k=2)[0][:, 1] / 1000.0
    d["estrato"] = pd.cut(d.vmc_km, bins=M.CORTES, labels=M.ETIQ, right=False)
    d["bloque"] = (np.floor(xy[:, 0] / M.BLOQUE_M).astype(int).astype(str) + "_" +
                   np.floor(xy[:, 1] / M.BLOQUE_M).astype(int).astype(str))

    cj = conjuntos(d, pred)
    hay = [f for f in FP.ORDEN if f in d.columns]
    if a.facetas:
        hay = hay[:a.facetas]
    X = {k: d[v].to_numpy(float) for k, v in cj.items()}
    finito = np.ones(len(d), bool)
    for v in X.values():
        finito &= np.isfinite(v).all(1)
    print(f"pool unificado: {len(d)} parcelas, {len(hay)} variables, {a.draws} draws, "
          f"{a.jobs} jobs")
    for k, v in cj.items():
        print(f"  {k:12s} {len(v):3d} predictores")
    print(d.groupby(["estrato", "source"], observed=True).size().unstack(fill_value=0)
          .to_string())

    filas, t0 = [], time.time()
    for i, fac in enumerate(hay, 1):
        ok = finito & np.isfinite(d[fac]).to_numpy()
        idx = np.flatnonzero(ok)
        y = d[fac].to_numpy(float)[idx]
        bl = d.bloque.to_numpy()[idx]
        est = d.estrato.to_numpy()[idx]
        for draw in range(a.draws):
            p = {}
            for nom in cj:
                for proto in ("aleatorio", "bloques"):
                    # El generador depende de (faceta, draw) y NO del conjunto ni del
                    # protocolo: los cinco bloques se evaluan sobre exactamente la misma
                    # particion, que es lo que vuelve comparable la diferencia entre curvas.
                    p[nom, proto] = M.oof(X[nom][idx], y, bl, M.semilla(fac, draw),
                                          a.jobs, proto)
            for e in M.ETIQ:
                m = (est == e)
                if m.sum() < MIN_TEST:
                    continue
                for nom in cj:
                    r = {}
                    for proto in ("aleatorio", "bloques"):
                        v = p[nom, proto][m]
                        r[proto] = M.r2(y[m][np.isfinite(v)], v[np.isfinite(v)])
                    filas.append(dict(faceta=fac, conjunto=nom, estrato=e, draw=draw,
                                      n_test=int(m.sum()), R2_aleatorio=r["aleatorio"],
                                      R2_bloques=r["bloques"],
                                      optimismo=r["aleatorio"] - r["bloques"]))
        pd.DataFrame(filas).to_csv(SALIDA, index=False)
        print(f"  [{i}/{len(hay)}] {fac:24s} {time.time() - t0:6.0f} s")

    t = pd.DataFrame(filas)
    t["procedencia"] = (f"scripts/163_conjuntos_por_densidad.py, {a.draws} draws, "
                        f"MIN_TEST={MIN_TEST}, conjuntos de Biodiversity_Global/08_rf_nulos")
    t.to_csv(SALIDA, index=False)
    print(f"\n-> {SALIDA}")
    print("\nOPTIMISMO MEDIANO POR CONJUNTO Y DENSIDAD")
    print(t.pivot_table(index="conjunto", columns="estrato", values="optimismo",
                        aggfunc="median").reindex(list(cj))[M.ETIQ].round(3).to_string())


if __name__ == "__main__":
    main()
