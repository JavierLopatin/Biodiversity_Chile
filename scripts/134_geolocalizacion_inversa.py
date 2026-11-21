#!/usr/bin/env python3
"""Cuanta geografia llevan los predictores: predecir la posicion de la parcela desde ellos.

El paper mide el SINTOMA -- que el modelo nulo geografico iguala o supera al diseno completo
en casi todas las facetas. Esto mide la CAUSA. Es la inversion de Ploton et al. (2020): si el
stack de predictores puede decir DONDE esta una parcela, entonces cualquier modelo ajustado
sobre el stack dispone de la geografia aunque nadie se la haya dado, y el nulo deja de ser una
comparacion severa para pasar a ser la explicacion.

La respuesta son las coordenadas de area igual de la parcela, en metros, y el error se reporta
en kilometros. Se mide bajo DOS esquemas, porque la diferencia entre ellos es informativa:

    aleatorio   vecinos de la misma zona estan en entrenamiento. Mide cuanta huella espacial
                hay en el stack cuando se permite interpolar.
    bloques     los mismos bloques de 20 km del paper. Mide lo que queda cuando el modelo
                tiene que ubicar una parcela de una zona que nunca vio.

Tres stacks, para saber que bloque aporta la huella:

    gm + clima + topografia   el diseno del paper
    gm                        solo reflectancia
    clima                     solo clima, que es una grilla interpolada desde estaciones y
                              por eso el sospechoso obvio

Salida: `results/tables/geolocalizacion_inversa.csv`.

Uso:
    python scripts/134_geolocalizacion_inversa.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "results" / "tables" / "geolocalizacion_inversa.csv"
RF = dict(n_estimators=300, min_samples_leaf=2, max_features=0.33, n_jobs=-1, random_state=0)


def bloques(nombre: str) -> dict:
    """Prefijos de columna que definen cada stack."""
    return {"gm_clima_topo": None, "gm": ("gm_",), "clima": ("clim_",)}[nombre]


def main() -> None:
    spec = importlib.util.spec_from_file_location(
        "s114", ROOT / "scripts" / "114_diagnostico_generalizacion.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["s114"] = m
    spec.loader.exec_module(m)

    X, ids, _lat = m.diseno()
    cols = m.diseno.__doc__ and None            # los nombres se recuperan abajo
    # `diseno` devuelve el array ya numerico; se reconstruyen los nombres igual que alla
    gm = pd.read_parquet(DERIVED / "gm_center_nc.parquet")
    cl = pd.read_parquet(DERIVED / "climate_unified.parquet")
    if cl.index.name:
        cl = cl.reset_index()
    tp = (pd.read_parquet(DERIVED / "topography_unified.parquet")
          .rename(columns={"plot_id": "PlotObservationID"}))
    pl = pd.read_parquet(DERIVED / "plots_unified.parquet")[
        ["PlotObservationID", "lat", "X_m", "Y_m"]]
    d = (gm.merge(cl, on="PlotObservationID").merge(tp, on="PlotObservationID")
         .merge(pl, on="PlotObservationID"))
    nombres = [c for c in d.columns if c not in ("PlotObservationID", "lat", "X_m", "Y_m")
               and pd.api.types.is_numeric_dtype(d[c])]
    Xf = d[nombres].to_numpy(float)
    ok = np.isfinite(Xf).all(1) & np.isfinite(d[["X_m", "Y_m"]].to_numpy()).all(1)
    Xf, d = Xf[ok], d[ok].reset_index(drop=True)
    XY = d[["X_m", "Y_m"]].to_numpy(float)
    print(f"{len(d)} parcelas, {len(nombres)} predictores "
          f"({sum(c.startswith('gm_') for c in nombres)} gm, "
          f"{sum(c.startswith('clim_') for c in nombres)} clima, resto topografia)")

    folds = pd.read_parquet(DERIVED / "cv_folds_unified_block20.parquet")
    part_bloque = []
    for _, g in folds.groupby("held_out"):
        te = d.PlotObservationID.isin(g.loc[g.split == "test", "PlotObservationID"]).to_numpy()
        tr = d.PlotObservationID.isin(g.loc[g.split == "train", "PlotObservationID"]).to_numpy()
        if te.sum() >= 30:
            part_bloque.append((tr, te))
    kf = KFold(5, shuffle=True, random_state=0)
    part_azar = [(np.isin(np.arange(len(d)), a), np.isin(np.arange(len(d)), b))
                 for a, b in kf.split(Xf)]

    filas = []
    # DOS REFERENCIAS, adoptadas de la version global de este mismo diagnostico. Sin ellas los
    # kilometros solo se leen como razon entre bloques de predictores; con ellas se leen en
    # terminos absolutos, y las dos escalas del paper se vuelven comparables pese a que sus
    # dominios difieren en un orden de magnitud.
    #   piso       distancia a la parcela de ENTRENAMIENTO mas cercana, bajo los mismos
    #              pliegues. Un bosque aleatorio no puede ubicar una parcela mas cerca que
    #              el ejemplo mas cercano que vio, asi que es cota inferior del error.
    #   centroide  predecir siempre el centro del entrenamiento: el error sin informacion.
    for nombre, part in (("aleatorio", part_azar), ("bloques_20km", part_bloque)):
        piso, centro = np.full(len(d), np.nan), np.full(len(d), np.nan)
        for tr, te in part:
            A, B = XY[te], XY[tr]
            piso[te] = np.array([np.hypot(B[:, 0] - a0, B[:, 1] - a1).min()
                                 for a0, a1 in A])
            centro[te] = np.linalg.norm(A - B.mean(0), axis=1)
        for etiqueta, v in (("piso_vecino", piso), ("centroide", centro)):
            e = v[np.isfinite(v)] / 1000.0
            filas.append(dict(stack=etiqueta, n_predictores=0, esquema=nombre, n=len(e),
                              mediana_km=float(np.median(e)),
                              rmse_km=float(np.sqrt((e ** 2).mean())),
                              p90_km=float(np.percentile(e, 90))))
            print(f"  {etiqueta:14s} {nombre:13s} mediana {np.median(e):6.1f} km")

    for stack in ("gm_clima_topo", "gm", "clima"):
        pref = bloques(stack)
        sel = ([i for i, c in enumerate(nombres) if c.startswith(pref)] if pref
               else list(range(len(nombres))))
        for esquema, part in (("aleatorio", part_azar), ("bloques_20km", part_bloque)):
            err = np.full(len(d), np.nan)
            for tr, te in part:
                p = RandomForestRegressor(**RF).fit(Xf[np.ix_(tr, sel)], XY[tr])
                err[te] = np.linalg.norm(p.predict(Xf[np.ix_(te, sel)]) - XY[te], axis=1)
            e = err[np.isfinite(err)] / 1000.0
            filas.append(dict(stack=stack, n_predictores=len(sel), esquema=esquema,
                              n=len(e), mediana_km=np.median(e),
                              rmse_km=float(np.sqrt((e ** 2).mean())),
                              p90_km=float(np.percentile(e, 90))))
            print(f"  {stack:14s} {esquema:13s} mediana {np.median(e):6.1f} km   "
                  f"RMSE {np.sqrt((e**2).mean()):6.1f} km")

    f = pd.DataFrame(filas)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(OUT, index=False)
    print(f"\n-> {OUT}")
    print(f.round(1).to_string(index=False))
    # referencia: cuanto mide el pais, para que el error se lea contra algo
    ext = np.linalg.norm(XY.max(0) - XY.min(0)) / 1000.0
    print(f"\nreferencia: diagonal del dominio muestreado = {ext:.0f} km; "
          f"una prediccion al azar erraria del orden de {ext/3:.0f} km")


if __name__ == "__main__":
    main()
