#!/usr/bin/env python3
"""Un eje de GENERO, es la misma cantidad que un eje de ESPECIE?

POR QUE EXISTE. La replica global no puede sostener una ordenacion de especie: sus ejes los
domina un solo bioma --- 0,78 a 0,91 de la suma de cuadrados de cada eje --- porque solo el
7,6 % de los pares de parcelas comparte una especie, asi que el eje identifica la region
floristica en vez de medir un gradiente dentro de ella. A nivel de GENERO el 34,8 % de los
pares comparte taxon y la dominancia baja a 0,34--0,47, asi que el genero es la salida natural.

La pregunta que este script contesta es la otra mitad: si un eje de genero puede ocupar el
lugar de uno de especie en la misma banda de la figura 5, o si eso seria repetir el problema de
MPD/MNTD --- mismo rotulo, distinta cantidad. Se mide donde se puede medir, que es el pool
nacional, porque ahi existen los dos a la vez.

RECETA IDENTICA A LOS DOS LADOS, que es lo unico que vuelve interpretable la correlacion:
presencia/ausencia sobre el pool lenoso, distancia de Jaccard, Isomap con k = 30 y tres ejes,
que son los parametros de `scripts/52`. La unica diferencia entre las dos corridas es si la
columna de la matriz es la especie o el genero.

El control de que la maquinaria es comparable va en la misma salida: este Isomap de
`scikit-learn` contra el de `vegan` que calculo el paper, sobre las MISMAS especies.

Salida: `results/tables/rango_taxonomico.csv`.

Uso:
    python scripts/164_rango_taxonomico.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.manifold import Isomap

RAIZ = Path(__file__).resolve().parents[1]
DERIVED = RAIZ / "data" / "derived"
SALIDA = RAIZ / "results" / "tables" / "rango_taxonomico.csv"
K, N_EJES = 30, 3


def ejes(occ: pd.DataFrame, col: str) -> pd.DataFrame:
    m = (occ.assign(v=1).pivot_table(index="PlotObservationID", columns=col, values="v",
                                     aggfunc="max", fill_value=0).astype(bool))
    d = squareform(pdist(m.values, metric="jaccard"))
    emb = Isomap(n_neighbors=K, n_components=N_EJES,
                 metric="precomputed").fit_transform(d)
    return pd.DataFrame(emb, index=m.index,
                        columns=[f"{col}{i + 1}" for i in range(N_EJES)])


def main() -> None:
    occ = pd.read_parquet(DERIVED / "occurrences_unified.parquet")
    lk = pd.read_csv(DERIVED / "growth_form_lookup.csv")
    occ = occ[occ.species.isin(set(lk.loc[lk.forma == "lenosa", "species"]))].copy()
    occ["genero"] = occ.species.str.split().str[0]

    resp = pd.read_parquet(DERIVED / "unified_diversity_responses_woody.parquet")
    paper = [c for c in resp.columns
             if c.startswith("isomap") and c.endswith("_pa_unified")]
    ref = resp[["PlotObservationID", *paper]].dropna()
    occ = occ[occ.PlotObservationID.isin(set(ref.PlotObservationID))]

    esp, gen = ejes(occ, "species"), ejes(occ, "genero")
    j = ref.set_index("PlotObservationID").join(esp, how="inner").join(gen, how="inner")
    print(f"{len(j)} parcelas, {occ.species.nunique()} especies lenosas, "
          f"{occ.genero.nunique()} generos")

    filas = []
    for i in range(N_EJES):
        # El signo de un eje de ordenacion es arbitrario, asi que la comparacion va en |rho|.
        filas.append(dict(
            eje=i + 1,
            rho_especie_genero=round(abs(spearmanr(j[f"species{i + 1}"],
                                                   j[f"genero{i + 1}"]).statistic), 3),
            rho_control_vegan=round(abs(spearmanr(j[paper[i]],
                                                  j[f"species{i + 1}"]).statistic), 3)))
    t = pd.DataFrame(filas)
    t["n_parcelas"] = len(j)
    t["n_especies"] = occ.species.nunique()
    t["n_generos"] = occ.genero.nunique()
    t["procedencia"] = (f"scripts/164_rango_taxonomico.py, Jaccard p/a, Isomap k={K}, "
                        f"{N_EJES} ejes; control contra los ejes de vegan del paper")
    t.to_csv(SALIDA, index=False)
    print(t.to_string(index=False))
    print(f"\n-> {SALIDA}")


if __name__ == "__main__":
    main()
