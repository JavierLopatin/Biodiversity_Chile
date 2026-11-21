#!/usr/bin/env python3
"""Lo que el esquema de validacion le hace al signo de la conclusion, no solo a su tamano.

El estudio global encontro que bajo folds aleatorios el aporte de la reflectancia SOBRE EL
CLIMA se desvanece o cambia de signo: en riqueza pasa de +0,007 con bloques de 20 km a -0,022
con folds aleatorios. El mecanismo propuesto es que los folds aleatorios filtran posicion del
entrenamiento al test, el clima ES posicion --ubica una parcela a 2,8-4,1 veces el piso-- y por
eso el nulo climatico se beneficia mas que el diseno. El protocolo mas optimista es el que
borra el resultado.

Chile no tenia con que responder lo mismo: `optimism_gap.csv` viene de la fase de tamizaje y no
incluye una corrida de clima solo. Esto lo corre.

Dos esquemas, dos conjuntos de predictores, las 17 variables del texto principal. Los folds
aleatorios van estratificados por banda de latitud de 2 grados, que es el analogo chileno de la
estratificacion por bioma del global: sin estratificar, con un muestreo tan alargado, un fold
puede quedarse sin un extremo del gradiente.

Salida: `results/tables/optimismo_invierte.csv`.

Uso:
    python scripts/148_optimismo_invierte.py [--jobs 4]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "results" / "tables" / "optimismo_invierte.csv"
SALIDA_TEST = ROOT / "results" / "tables" / "optimismo_invierte_test.csv"
sys.path.insert(0, str(ROOT / "src"))
from biodiv import facetas_paper as FP          # noqa: E402

BANDA = 2.0
FUENTE = {
    **{f: "unified_diversity_responses_woody.parquet" for f in
       ["hill_q0_unified", "lcbd_pa_unified", "lcbd_freq_unified",
        *[f"isomap{i}_pa_unified" for i in (1, 2, 3)]]},
    "lcbd_count_sorensen": "lcbd_count_sorensen_unified_padded_woody.parquet",
    **{f"td_inext_q{q}": "td_inext_coverage_unified_padded_woody.parquet" for q in (0, 1, 2)},
    **{f"pd_inext_q{q}": "pd_inext_coverage_unified_padded_woody.parquet" for q in (0, 1, 2)},
    **{f: "unified_phylo_responses_woody.parquet" for f in
       ["mpd_unified", "mntd_unified", "ses_pd_unified"]},
    "dark_n_unified": "unified_dark_diversity_woody.parquet",
}


def datos() -> tuple[pd.DataFrame, list[str]]:
    gm = pd.read_parquet(DERIVED / "gm_center_nc.parquet")
    cl = pd.read_parquet(DERIVED / "climate_unified.parquet")
    if cl.index.name:
        cl = cl.reset_index()
    tp = (pd.read_parquet(DERIVED / "topography_unified.parquet")
          .rename(columns={"plot_id": "PlotObservationID"}))
    pl = pd.read_parquet(DERIVED / "plots_unified.parquet")[
        ["PlotObservationID", "lon", "lat", "X_m", "Y_m"]]
    d = gm.merge(cl, on="PlotObservationID").merge(tp, on="PlotObservationID").merge(
        pl, on="PlotObservationID")
    for f, src in FUENTE.items():
        t = pd.read_parquet(DERIVED / src)
        if f in t.columns:
            d = d.merge(t[["PlotObservationID", f]], on="PlotObservationID", how="left")
    reservadas = {"PlotObservationID", "X_m", "Y_m", "lon", "lat", *FUENTE}
    pred = [c for c in d.columns if c not in reservadas and pd.api.types.is_numeric_dtype(d[c])]
    return d.reset_index(drop=True), pred


def r2(o, p) -> float:
    o, p = np.asarray(o, float), np.asarray(p, float)
    return float(1 - ((p - o) ** 2).sum() / ((o - o.mean()) ** 2).sum())


def r2_banda(o, p, banda) -> float:
    """R2 tras centrar observado y predicho dentro de la banda. La referencia pasa a ser 0."""
    df = pd.DataFrame({"o": o, "p": p, "b": banda})
    g = df.groupby("b")
    oc = (df.o - g.o.transform("mean")).to_numpy()
    pc = (df.p - g.p.transform("mean")).to_numpy()
    return float(1 - ((pc - oc) ** 2).sum() / (oc ** 2).sum())


def oof(X, y, folds, jobs) -> np.ndarray:
    p = np.full(len(y), np.nan)
    for k in np.unique(folds):
        te = folds == k
        if te.sum() < 10 or (~te).sum() < 50:
            continue
        m = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.33,
                                  n_jobs=jobs, random_state=0).fit(X[~te], y[~te])
        p[te] = m.predict(X[te])
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()

    d, pred = datos()
    banda = (np.floor(d.lat / BANDA) * BANDA).to_numpy()
    bloque = (np.floor(d.X_m / 20000).astype(int).astype(str) + "_" +
              np.floor(d.Y_m / 20000).astype(int).astype(str)).to_numpy()
    rng = np.random.default_rng(0)

    # Aleatorio ESTRATIFICADO por banda; por bloques, bloques enteros a un fold.
    f_azar = np.empty(len(d), int)
    for b in np.unique(banda):
        m = banda == b
        f_azar[m] = rng.permutation(np.arange(m.sum()) % 5)
    u = pd.unique(bloque)
    f_bloque = pd.Series(rng.integers(0, 5, len(u)), index=u).reindex(bloque).to_numpy()

    conj = {"clima": [c for c in pred if not c.startswith("gm_")], "gm_clima": pred}
    print(f"{len(d)} parcelas | clima {len(conj['clima'])} predictores, "
          f"gm_clima {len(conj['gm_clima'])}")
    filas = []
    for fac in FP.ORDEN:
        if fac not in d.columns:
            continue
        y = d[fac].to_numpy(float)
        for esquema, folds in (("aleatorio", f_azar), ("bloques_20km", f_bloque)):
            fila = {"faceta": fac, "esquema": esquema}
            for nom, cols in conj.items():
                X = d[cols].to_numpy(float)
                ok = np.isfinite(y) & np.isfinite(X).all(1)
                if ok.sum() < 200:
                    continue
                p = oof(X[ok], y[ok], folds[ok], a.jobs)
                m = np.isfinite(p)
                fila[f"R2_{nom}"] = r2(y[ok][m], p[m])
                fila[f"R2banda_{nom}"] = r2_banda(y[ok][m], p[m], banda[ok][m])
                fila["n"] = int(m.sum())
            if "R2_clima" in fila and "R2_gm_clima" in fila:
                fila["margen"] = fila["R2_gm_clima"] - fila["R2_clima"]
                fila["margen_banda"] = fila["R2banda_gm_clima"] - fila["R2banda_clima"]
                filas.append(fila)
        pd.DataFrame(filas).to_csv(OUT, index=False)
        u2 = [x for x in filas if x["faceta"] == fac]
        if len(u2) == 2:
            print(f"  {FP.LAB.get(fac, fac):22s} margen en banda  "
                  f"bloques {u2[1]['margen_banda']:+.3f}   aleatorio {u2[0]['margen_banda']:+.3f}")

    f = pd.DataFrame(filas)
    f.to_csv(OUT, index=False)
    print(f"\n-> {OUT}")
    print(f.groupby("esquema")[["margen", "margen_banda"]].mean().round(4).to_string())
    prueba(f)


def prueba(f: pd.DataFrame) -> None:
    """El test pareado: ¿cambia el PROTOCOLO el margen, no solo los scores?

    Es la afirmacion que el titulo del paper sostiene, asi que necesita un numero y no una
    impresion. El par es (variable de respuesta, protocolo) sobre el MISMO modelo y las mismas
    parcelas, asi que la prueba pareada es la correcta.

    LIMITE QUE HAY QUE DECLARAR EN EL PAPER: trata las diecisiete variables como replicas
    independientes y no lo son --- Isomap 1/2/3 salen de una sola ordenacion y los tres LCBD
    comparten metodo ---, asi que el n efectivo es menor que diecisiete y el p es optimista.
    Se reporta igual porque la alternativa es no reportar ninguno.
    """
    from scipy import stats
    p = f.pivot(index="faceta", columns="esquema", values="margen_banda").dropna()
    dif = p["bloques_20km"] - p["aleatorio"]
    w = stats.wilcoxon(p["bloques_20km"], p["aleatorio"])
    t = stats.ttest_rel(p["bloques_20km"], p["aleatorio"])
    res = pd.DataFrame([dict(
        n_variables=len(p),
        mediana_bloques=p["bloques_20km"].median(),
        mediana_aleatorio=p["aleatorio"].median(),
        retencion=p["aleatorio"].median() / p["bloques_20km"].median(),
        n_encogen=int((dif > 0).sum()),
        dif_media=dif.mean(), dif_sd=dif.std(),
        wilcoxon_W=w.statistic, wilcoxon_p=w.pvalue,
        t_pareado=t.statistic, t_p=t.pvalue)])
    res.to_csv(SALIDA_TEST, index=False)
    print(f"\nPRUEBA PAREADA --- el protocolo cambia el margen, no solo el score")
    print(f"  mediana del margen: bloques {res.mediana_bloques.iloc[0]:+.4f}  "
          f"aleatorio {res.mediana_aleatorio.iloc[0]:+.4f}  "
          f"(retiene {res.retencion.iloc[0]:.1%})")
    print(f"  encogen con folds aleatorios: {res.n_encogen.iloc[0]} de {res.n_variables.iloc[0]}")
    print(f"  Wilcoxon W={res.wilcoxon_W.iloc[0]:.1f} p={res.wilcoxon_p.iloc[0]:.5f}   "
          f"t={res.t_pareado.iloc[0]:.3f} p={res.t_p.iloc[0]:.5f}")
    print(f"-> {SALIDA_TEST}")


if __name__ == "__main__":
    main()
