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
    tabla_tex(t)


ROTULO = {
    "clim_map": "Annual precipitation", "clim_mat": "Mean annual temperature",
    "clim_tmax_warmest": "Maximum temperature, warmest month",
    "clim_tmin_coldest": "Minimum temperature, coldest month",
    "clim_dtr": "Diurnal temperature range",
    "clim_p_seasonality_cv": "Precipitation seasonality",
    "clim_t_seasonality_sd": "Temperature seasonality",
    "clim_p_driest_quarter": "Precipitation, driest quarter",
    "clim_p_wettest_quarter": "Precipitation, wettest quarter",
    "clim_t_warmest_quarter": "Temperature, warmest quarter",
    "clim_t_coldest_quarter": "Temperature, coldest quarter",
    "clim_p_summer_frac": "Summer fraction of precipitation",
    "clim_demartonne": "De Martonne aridity index",
    "clim_p_interannual_cv": "Interannual variability of precipitation",
    "gm_count": "Number of valid observations",
    "gm_band_blue": "Blue", "gm_band_green": "Green", "gm_band_red": "Red",
    "gm_band_nir": "Near infrared", "gm_band_swir1": "Shortwave infrared 1",
    "gm_band_swir2": "Shortwave infrared 2", "gm_ndvi": "NDVI", "gm_evi": "EVI",
    "gm_kndvi": "kNDVI", "gm_nbr": "NBR", "gm_savi": "SAVI",
    "gm_emad": "Euclidean median absolute deviation",
    "gm_smad": "Spectral median absolute deviation",
    "gm_bcmad": "Bray--Curtis median absolute deviation",
}
TITULO = {"clima": "Climate", "reflectancia": "Landsat geomedian"}


def tabla_tex(t: pd.DataFrame) -> None:
    """La tabla suplementaria, desde el mismo CSV: una fila por predictor y la mediana."""
    falta = sorted(set(t.variable) - set(ROTULO))
    assert not falta, f"predictores sin rotulo: {falta}"
    f = lambda v: f"${v:.3f}$".replace("-", "{-}")                          # noqa: E731
    cols = ["R2_posicion", "frac_dentro_5km", "frac_dentro_10km"]
    L = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
         r"\caption{How much of each predictor is already held by plot position. $R^2$ of a "
         r"random forest of longitude, latitude and elevation predicting the variable under "
         r"20\,km spatial blocks, and the fraction of its variance that remains among plots "
         r"sharing a 5\,km or a 10\,km cell (cells with at least " + str(MIN_CELDA)
         + r" plots).}", r"\label{tab:s-clima}", r"\begin{tabular}{lrrr}", r"\toprule",
         r"Predictor & $R^2$ from position & Within 5\,km cells & Within 10\,km cells \\\\",
         r"\midrule"]
    for b, g in t.groupby("bloque", sort=False):
        L.append(rf"\multicolumn{{4}}{{l}}{{\textit{{{TITULO[b]}}}}} \\\\")
        L += [" & ".join([ROTULO[r.variable]] + [f(r[c]) for c in cols]) + r" \\\\"
              for _, r in g.iterrows()]
        L.append(" & ".join([r"\quad Median"] + [f(g[c].median()) for c in cols]) + r" \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    salida = SALIDA.with_name("S_clima_desde_posicion.tex")
    salida.write_text("\n".join(L).replace("\\\\", "\\").replace("\\", "\\"))
    print("->", salida)


if __name__ == "__main__":
    main()
