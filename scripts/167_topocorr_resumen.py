#!/usr/bin/env python3
"""La correccion topografica sobre el bloque de reflectancia, contra su propio nulo.

POR QUE EXISTE. El global corrige la reflectancia por terreno (SCS+C) y Chile no, y Metodos
tiene que decir por que esa asimetria no es una omision. La respuesta esta medida en
`results/models_topocorr/r2_by_slope.csv` (scripts/98), pero ese archivo tiene 580 filas
entre indices, especificaciones, clases de pendiente y diez sorteos nulos. Esta tabla
destila de ahi la unica comparacion que el manuscrito cita: el bloque del geomediano de las
seis bandas --- que es el `gm` del diseno `RFG4c` --- corregido con el estimador temporal
`tcfe`, contra el rango de los sorteos nulos en la misma celda.

EL NULO ES LO QUE DA SENTIDO AL NUMERO. Un delta de 0,005 en $R^2$ no se juzga contra cero,
porque cualquier perturbacion de los predictores de ese tamano reordena un random forest.
`scripts/99` construye el nulo permutando entre observaciones el vector de factores de
correccion de las seis bandas, tratado como unidad: conserva la magnitud, la distribucion y
la correlacion entre bandas, y destruye solo la alineacion con el terreno y el sol. Si el
delta de la correccion cae dentro del rango de los nulos, la correccion no aporta.

Salida: `results/tables/topocorr_resumen.csv`.

Uso:
    python scripts/167_topocorr_resumen.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
ENTRADA = RAIZ / "results" / "models_topocorr" / "r2_by_slope.csv"
SALIDA = RAIZ / "results" / "tables" / "topocorr_resumen.csv"

SPEC, INDICE, EST = "gm", "bandas", "tcfe"


def main() -> None:
    d = pd.read_csv(ENTRADA)
    g = d[(d.spec == SPEC) & (d["index"] == INDICE)]
    assert len(g), (SPEC, INDICE)
    nulos = g[g.version.str.startswith("null")]
    assert len(nulos), "sin sorteos nulos no hay con que comparar el delta"

    filas = []
    for (tgt, cls), b in g.groupby(["target", "slope_cls"]):
        corr = b[b.version == EST]
        nl = b[b.version.str.startswith("null")]
        assert len(corr) == 1, (tgt, cls, len(corr))
        filas.append(dict(
            target=tgt, clase_pendiente=cls, n=int(corr.n.iloc[0]),
            R2_nc=round(float(b[b.version == "nc"].R2.iloc[0]), 4),
            dR2_correccion=round(float(corr.dR2.iloc[0]), 4),
            dR2_nulo_min=round(float(nl.dR2.min()), 4),
            dR2_nulo_max=round(float(nl.dR2.max()), 4),
            n_nulos=len(nl),
            dentro_del_nulo=int(nl.dR2.min() <= corr.dR2.iloc[0] <= nl.dR2.max()),
        ))

    t = pd.DataFrame(filas).sort_values(["target", "clase_pendiente"])
    t["procedencia"] = (f"scripts/167_topocorr_resumen.py de results/models_topocorr/"
                        f"r2_by_slope.csv; spec={SPEC}, index={INDICE}, estimador={EST}")
    t.to_csv(SALIDA, index=False)
    print(t.drop(columns="procedencia").to_string(index=False))
    print(f"\ndentro del rango nulo: {int(t.dentro_del_nulo.sum())} de {len(t)} celdas")
    print(f"delta de la correccion : {t.dR2_correccion.min():+.4f} a "
          f"{t.dR2_correccion.max():+.4f}")
    print(f"rango de los nulos     : {t.dR2_nulo_min.min():+.4f} a {t.dR2_nulo_max.max():+.4f}")
    print(f"-> {SALIDA}")


if __name__ == "__main__":
    main()
