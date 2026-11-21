#!/usr/bin/env python3
"""Que tan lejos deja el block CV de 20 km al vecino de entrenamiento mas cercano.

El paper justifica el bloque de 20 km por la distancia a la que un mapa tendria que predecir.
Esta medicion responde otra cosa: cuanta vecindad SIGUE habiendo dentro del entrenamiento
despues de bloquear. Importa porque es la diferencia entre el block CV y el leave-one-out con
buffer de `scripts/135` -- un bloque separa test de entrenamiento solo por el borde del bloque,
asi que una parcela cerca del borde conserva vecinos al otro lado, y la mediana lo esconde.

Salida: `results/tables/vecindad_block_cv.csv`.

Uso:
    python scripts/141_vecindad_block_cv.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "vecindad_block_cv.csv"
UMBRALES = (1, 2, 5, 10, 20)


def main() -> None:
    p = pd.read_parquet(ROOT / "data" / "derived" / "plots_unified.parquet")
    xy = p[["X_m", "Y_m"]].to_numpy(float) / 1000.0
    bloque = (np.floor(p.X_m / 20000).astype(int).astype(str) + "_" +
              np.floor(p.Y_m / 20000).astype(int).astype(str)).to_numpy()
    u = pd.unique(bloque)
    # Mismos pliegues que la evaluacion: bloques enteros a uno de cinco, semilla fija.
    fold = pd.Series(np.random.default_rng(0).integers(0, 5, len(u)),
                     index=u).reindex(bloque).to_numpy()

    dnn = np.empty(len(p))
    for k in range(5):
        te = np.flatnonzero(fold == k)
        tr = xy[fold != k]
        for i in te:
            dnn[i] = np.hypot(tr[:, 0] - xy[i, 0], tr[:, 1] - xy[i, 1]).min()

    fila = {"n": len(p), "n_bloques": len(u)}
    for q in (5, 25, 50, 75, 95):
        fila[f"p{q}_km"] = round(float(np.percentile(dnn, q)), 2)
    for r in UMBRALES:
        fila[f"frac_bajo_{r}km"] = round(float((dnn < r).mean()), 4)
    pd.DataFrame([fila]).to_csv(OUT, index=False)
    print(f"-> {OUT}")
    print(pd.Series(fila).to_string())


if __name__ == "__main__":
    main()
