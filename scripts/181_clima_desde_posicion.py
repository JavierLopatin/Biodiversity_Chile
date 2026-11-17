#!/usr/bin/env python3
"""Cuanto del clima de una parcela se predice sabiendo solo donde esta.

La escalera pone la posicion como linea base y el clima como un bloque sobre ella. La razon es
que el clima en grilla es casi una funcion suave de la posicion --- en Chile, mas frio y mas
lluvia hacia el sur y hacia arriba ---, asi que un modelo con clima puede acertar por saber
donde esta la parcela. Este script le pone numero a esa frase, con las variables climaticas
que el paper usa y con la misma validacion.

Dos cantidades por variable climatica (`clim_*`):

    R2_posicion       R2 fuera de fold de un bosque con longitud, latitud y elevacion, bajo
                      bloques de 20 km. Cuanto del clima ya esta en la posicion.
    frac_dentro_5km   fraccion de la varianza de esa variable que queda DENTRO de celdas de 5
    frac_dentro_10km  y de 10 km (con al menos 3 parcelas). Cuanto puede variar el clima entre
                      parcelas vecinas, que es todo lo que puede explicar ahi.

Y las mismas dos fracciones para las variables de reflectancia (`gm_*`), como contraste: el
clima viene en grilla de 0.05 grados y la reflectancia en pixeles de 30 m.

Salida: results/tables/clima_desde_posicion.csv

Uso:
    python scripts/181_clima_desde_posicion.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from biodiv import bloques as BQ                                            # noqa: E402
from biodiv import cv as CV                                                 # noqa: E402

M170 = BQ.importar_script("m170", RAIZ / "scripts" / "170_escala_local.py")
M = M170.M
SALIDA = RAIZ / "results" / "tables" / "clima_desde_posicion.csv"
MIN_CELDA = 3


def frac_dentro(v: np.ndarray, cel: np.ndarray) -> float:
    s = pd.Series(v)
    n = s.groupby(cel).transform("size").to_numpy()
    m = n >= MIN_CELDA
    c = s[m] - s[m].groupby(cel[m]).transform("mean")
    return float((c ** 2).sum() / ((s[m] - s[m].mean()) ** 2).sum())


def main() -> None:
    jobs = max(1, (os.cpu_count() or 2) - 1)
    d, pred = M.datos()
    cl = [c for c in pred if c.startswith("clim_")]
    gm = [c for c in pred if c.startswith("gm_")]
    X = d[["lon", "lat", "elevation"]].to_numpy(float)
    xy = d[["X_m", "Y_m"]].to_numpy(float)
    bloque = CV.add_block_key(d, M.BLOQUE_M / 1000.0, xcol="X_m", ycol="Y_m").to_numpy()
    cel = {r: M170.celdas(xy, r * 1000.0) for r in (5, 10)}

    filas = []
    for bloque_var, cols in (("clima", cl), ("reflectancia", gm)):
        for c in cols:
            y = d[c].to_numpy(float)
            ok = np.isfinite(y) & np.isfinite(X).all(1)
            p = M.oof(X[ok], y[ok], bloque[ok], M.semilla(c, 0), jobs, "bloques")
            v = np.isfinite(p)
            r2 = 1 - ((y[ok][v] - p[v]) ** 2).sum() / ((y[ok][v] - y[ok][v].mean()) ** 2).sum()
            filas.append(dict(bloque=bloque_var, variable=c, n=int(ok.sum()), R2_posicion=r2,
                              frac_dentro_5km=frac_dentro(y[ok], cel[5][ok]),
                              frac_dentro_10km=frac_dentro(y[ok], cel[10][ok])))
    t = pd.DataFrame(filas)
    t["procedencia"] = ("scripts/181_clima_desde_posicion.py; bosque de lon, lat y elevacion, "
                        f"bloques de {M.BLOQUE_M / 1000:g} km; celdas con >= {MIN_CELDA} parcelas")
    t.to_csv(SALIDA, index=False)
    pd.set_option("display.width", 200)
    print(t.drop(columns="procedencia").round(3).to_string(index=False))
    print("\nmedianas por bloque:")
    print(t.groupby("bloque")[["R2_posicion", "frac_dentro_5km", "frac_dentro_10km"]]
          .agg(["median", "min", "max"]).round(3).to_string())
    print("->", SALIDA)


if __name__ == "__main__":
    main()
