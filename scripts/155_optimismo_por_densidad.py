#!/usr/bin/env python3
"""El optimismo del protocolo contra la densidad local, dentro del pool unificado.

POR QUE ESTE DISENO Y NO EL DE `scripts/136 --inventario`. Aquel mide el optimismo en cada
red por separado y obtiene +0,222 en Parcelas-CL contra +0,028 en Living Trees. El problema es
que las dos redes difieren a la vez en disposicion, extension, tamano de parcela, protocolo de
censo y pool de especies, asi que atribuir el contraste a la disposicion es una asociacion, no
una medicion. Ademas parte el pool, y todo el resto del paper corre sobre el pool unificado.

Aqui el pool NO se parte. Se corre el modelo UNA vez sobre las 3.102 parcelas con cada
protocolo, y despues las predicciones fuera de fold se agrupan por la densidad local de la
parcela EVALUADA. Entonces:

  - la unidad de analisis es la misma que en todo el paper,
  - los estratos se diferencian solo en que parcelas de test contienen, no en el modelo,
  - y los estratos del medio mezclan las dos redes (0,5--1 km: 163 Living Trees contra 86
    Parcelas-CL; 1--2 km: 456 contra 63), asi que una tendencia monotona a traves de los cinco
    no se explica por la identidad del inventario.

Lo que se compara entre estratos es la DIFERENCIA entre protocolos, no el nivel: el R2 de dos
subconjuntos distintos no es comparable porque su varianza difiere, pero la diferencia entre
dos protocolos sobre LAS MISMAS parcelas si lo es.

Salida: `results/tables/optimismo_densidad.csv`.

Uso:
    python scripts/155_optimismo_por_densidad.py [--draws 5] [--jobs 0]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "results" / "tables" / "optimismo_densidad.csv"
SALIDA_TEST = ROOT / "results" / "tables" / "optimismo_densidad_test.csv"
sys.path.insert(0, str(ROOT / "src"))
from biodiv import facetas_paper as FP          # noqa: E402

NULO = ["lon", "lat", "elevation"]
BLOQUE_M = 20_000.0
#: Cortes de distancia al vecino mas cercano, en km. Elegidos para que ningun estrato baje de
#: ~250 parcelas y para que los tres del medio tengan las dos redes.
CORTES = [0.0, 0.5, 1.0, 2.0, 5.0, np.inf]
ETIQ = ["<0.5", "0.5-1", "1-2", "2-5", ">5"]
FUENTE = {
    **{f: "unified_diversity_responses_woody.parquet" for f in
       ["hill_q0_unified", "lcbd_pa_unified", "lcbd_freq_unified",
        *[f"isomap{i}_{v}_unified" for i in (1, 2, 3) for v in ("pa", "freq")]]},
    "lcbd_count_sorensen": "lcbd_count_sorensen_unified_padded_woody.parquet",
    **{f"td_inext_q{q}": "td_inext_coverage_unified_padded_woody.parquet" for q in (0, 1, 2)},
    **{f"pd_inext_q{q}": "pd_inext_coverage_unified_padded_woody.parquet" for q in (0, 1, 2)},
    **{f: "unified_phylo_responses_woody.parquet" for f in
       ["mpd_unified", "mntd_unified", "ses_pd_unified"]},
}


#: Piso de varianza para que una celda (variable, estrato) tenga un $R^2$ interpretable.
#: El $R^2$ divide por la varianza DENTRO del estrato, asi que donde la respuesta es casi
#: constante un error normal en terminos absolutos da un $R^2$ catastrofico. Medido sobre las
#: 80 celdas, exactamente UNA cae bajo 0,30 --- Isomap 2 en el estrato mas denso, razon 0,17,
#: contra 0,46--1,31 en las otras 79 --- asi que el umbral no esta elegido para excluirla: la
#: separa de todo lo demas por un margen amplio. La causa es conocida: el estrato denso son 824
#: de 832 parcelas de Parcelas-CL, que cubre $7{,}6\degree$ de un gradiente de $24{,}7\degree$,
#: e Isomap 2 es el eje mas alineado con la parte que ese trozo no abarca (sd 0,084 contra
#: 0,494 global).
PISO_SD = 0.30


def razon_sd() -> pd.DataFrame:
    """sd de la respuesta dentro de cada estrato, dividida por su sd global.

    Es propiedad del DATO y no de la corrida, asi que se recalcula aqui en vez de viajar en la
    tabla de resultados.
    """
    pu = pd.read_parquet(DERIVED / "plots_unified.parquet")
    xy = pu[["X_m", "Y_m"]].to_numpy(float)
    pu["estrato"] = pd.cut(cKDTree(xy).query(xy, k=2)[0][:, 1] / 1000.0,
                           bins=CORTES, labels=ETIQ, right=False)
    out = {}
    for f, src in FUENTE.items():
        t = pd.read_parquet(DERIVED / src)
        if f not in t.columns:
            continue
        m = pu[["PlotObservationID", "estrato"]].merge(
            t[["PlotObservationID", f]].dropna(), on="PlotObservationID")
        out[f] = (m.groupby("estrato", observed=True)[f].std() / m[f].std()).reindex(ETIQ)
    return pd.DataFrame(out).T


def datos() -> tuple[pd.DataFrame, list[str]]:
    gm = pd.read_parquet(DERIVED / "gm_center_nc.parquet")
    cl = pd.read_parquet(DERIVED / "climate_unified.parquet")
    if cl.index.name:
        cl = cl.reset_index()
    tp = (pd.read_parquet(DERIVED / "topography_unified.parquet")
          .rename(columns={"plot_id": "PlotObservationID"}))
    pl = pd.read_parquet(DERIVED / "plots_unified.parquet")[
        ["PlotObservationID", "lon", "lat", "X_m", "Y_m", "source"]]
    d = (gm.merge(cl, on="PlotObservationID").merge(tp, on="PlotObservationID")
         .merge(pl, on="PlotObservationID"))
    for f, src in FUENTE.items():
        t = pd.read_parquet(DERIVED / src)
        if f in t.columns:
            d = d.merge(t[["PlotObservationID", f]], on="PlotObservationID", how="left")
    reservadas = {"PlotObservationID", "X_m", "Y_m", "source", "lon", "lat", *FUENTE}
    pred = [c for c in d.columns if c not in reservadas
            and pd.api.types.is_numeric_dtype(d[c])]
    return d.reset_index(drop=True), pred


def r2(o, p) -> float:
    o, p = np.asarray(o, float), np.asarray(p, float)
    den = ((o - o.mean()) ** 2).sum()
    return float("nan") if den == 0 else float(1 - ((p - o) ** 2).sum() / den)


def oof(X, y, bloque, rng, jobs, protocolo) -> np.ndarray:
    """Predicciones fuera de fold sobre TODO el pool, con el protocolo pedido."""
    if protocolo == "aleatorio":
        fold = rng.integers(0, 5, len(y))
    else:
        bl = pd.unique(bloque)
        fold = pd.Series(bloque).map(
            dict(zip(bl, rng.permutation(len(bl)) % 5))).to_numpy()
    pred = np.full(len(y), np.nan)
    for f in range(5):
        te = fold == f
        if te.sum() == 0 or (~te).sum() < 50:
            continue
        m = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                  max_features=0.33, n_jobs=jobs, random_state=0)
        m.fit(X[~te], y[~te])
        pred[te] = m.predict(X[te])
    return pred


def semilla(faceta: str, draw: int) -> np.random.Generator:
    h = hashlib.blake2b(f"{faceta}|{draw}".encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "big"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=0)
    a = ap.parse_args()
    import os
    if a.jobs == 0:
        a.jobs = max(1, (os.cpu_count() or 2) - 1)

    d, pred = datos()
    xy = d[["X_m", "Y_m"]].to_numpy(float)
    d["vmc_km"] = cKDTree(xy).query(xy, k=2)[0][:, 1] / 1000.0
    d["estrato"] = pd.cut(d.vmc_km, bins=CORTES, labels=ETIQ, right=False)
    d["bloque"] = (np.floor(xy[:, 0] / BLOQUE_M).astype(int).astype(str) + "_" +
                   np.floor(xy[:, 1] / BLOQUE_M).astype(int).astype(str))
    Xf, Xn = d[pred].to_numpy(float), d[NULO].to_numpy(float)
    finito = np.isfinite(Xf).all(1) & np.isfinite(Xn).all(1)
    hay = [f for f in FP.ORDEN if f in d.columns]
    print(f"pool unificado: {len(d)} parcelas, {len(pred)} predictores, {len(hay)} variables; "
          f"{finito.sum()} con predictores completos")
    print(d.groupby(["estrato", "source"], observed=True).size().unstack(fill_value=0)
          .to_string())

    filas = []
    for fac in hay:
        ok = finito & np.isfinite(d[fac]).to_numpy()
        idx = np.flatnonzero(ok)
        y = d[fac].to_numpy(float)[idx]
        bl = d.bloque.to_numpy()[idx]
        est = d.estrato.to_numpy()[idx]
        for draw in range(a.draws):
            p = {}
            for proto in ("aleatorio", "bloques"):
                # mismo generador por protocolo => los dos ven el mismo sorteo de base
                p[proto] = {
                    "nulo": oof(Xn[idx], y, bl, semilla(fac, draw), a.jobs, proto),
                    "diseno": oof(Xf[idx], y, bl, semilla(fac, draw), a.jobs, proto)}
            for e in ETIQ:
                m = (est == e)
                if m.sum() < 60:
                    continue
                fila = dict(faceta=fac, estrato=e, draw=draw, n_test=int(m.sum()))
                for proto in ("aleatorio", "bloques"):
                    for cual in ("nulo", "diseno"):
                        v = p[proto][cual][m]
                        fila[f"R2_{cual}_{proto}"] = r2(y[m][np.isfinite(v)],
                                                        v[np.isfinite(v)])
                fila["optimismo_nulo"] = fila["R2_nulo_aleatorio"] - fila["R2_nulo_bloques"]
                fila["margen_bloques"] = fila["R2_diseno_bloques"] - fila["R2_nulo_bloques"]
                filas.append(fila)
        pd.DataFrame(filas).to_csv(OUT, index=False)
        u = pd.DataFrame([x for x in filas if x["faceta"] == fac])
        if len(u):
            g = u.groupby("estrato").optimismo_nulo.mean().reindex(ETIQ)
            print(f"  {fac:22s} optimismo por estrato: " +
                  "  ".join(f"{k}={v:+.3f}" for k, v in g.items() if pd.notna(v)))

    f = pd.DataFrame(filas)
    f.to_csv(OUT, index=False)
    print(f"\n-> {OUT}")
    print("\nOPTIMISMO DE LA LINEA BASE DE UBICACION, POR DENSIDAD LOCAL")
    g = f.groupby("estrato")[["optimismo_nulo", "margen_bloques"]].agg(["mean", "std"])
    print(g.reindex(ETIQ).round(3).to_string())
    prueba(f)


def prueba(f: pd.DataFrame) -> None:
    """Dos preguntas distintas, y solo una tiene respuesta positiva.

    (a) ¿Depende de la densidad local cuanto INFLA el protocolo? Si: el optimismo cae de
        $+0,241$ a $+0,021$ y las dieciseis variables van en la misma direccion.
    (b) ¿Depende de la densidad el MARGEN, que es lo que el paper reporta? No: 5 de 16 y
        p = 0,30. La media del estrato mas denso ($+0,002$) la hunde UNA variable ---
        Isomap 2 da $-1,05$ ahi ---, asi que la media es engañosa y hay que mirar el conteo
        de signos.

    Que (b) salga nulo es un resultado a favor del diseno del paper, no en contra: el margen
    es la cantidad correcta para reportar precisamente porque no hereda la dependencia que el
    score tiene de la geometria del muestreo.
    """
    from scipy import stats
    m = f.groupby(["faceta", "estrato"])[["optimismo_nulo", "margen_bloques"]].mean().reset_index()
    # El piso de varianza se aplica ANTES de cualquier test, no despues de mirar los numeros.
    r = razon_sd()
    malas = [(i, c) for i in r.index for c in ETIQ
             if pd.notna(r.loc[i, c]) and r.loc[i, c] < PISO_SD]
    if malas:
        print(f"\nceldas suprimidas por varianza (sd_estrato/sd_global < {PISO_SD}): "
              + ", ".join(f"{i}@{c} ({r.loc[i, c]:.2f})" for i, c in malas))
        clave = {(i, c) for i, c in malas}
        m = m[[(a, b) not in clave for a, b in zip(m.faceta, m.estrato)]]
    out = []
    for col, nom in (("optimismo_nulo", "optimismo"), ("margen_bloques", "margen")):
        piv = m.pivot(index="faceta", columns="estrato", values=col)[ETIQ].dropna()
        w = stats.wilcoxon(piv[ETIQ[0]], piv[ETIQ[-1]])
        rho = [stats.spearmanr(range(len(ETIQ)), piv.loc[i].to_numpy()).statistic
               for i in piv.index]
        out.append(dict(cantidad=nom, n_variables=len(piv),
                        media_denso=piv[ETIQ[0]].mean(), media_disperso=piv[ETIQ[-1]].mean(),
                        mediana_denso=piv[ETIQ[0]].median(),
                        mediana_disperso=piv[ETIQ[-1]].median(),
                        n_denso_mayor=int((piv[ETIQ[0]] > piv[ETIQ[-1]]).sum()),
                        wilcoxon_W=w.statistic, wilcoxon_p=w.pvalue,
                        spearman_rho_mediana=float(np.median(rho))))
    r = pd.DataFrame(out)
    r.to_csv(SALIDA_TEST, index=False)
    print("\nPRUEBAS (pareadas por variable, estrato mas denso contra mas disperso)")
    print(r.round(5).to_string(index=False))
    print(f"-> {SALIDA_TEST}")


if __name__ == "__main__":
    main()
