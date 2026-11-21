#!/usr/bin/env python3
"""Los margenes de la reflectancia en la MISMA forma, para aislar la linea base.

POR QUE EXISTE. El manuscrito reporta tres margenes sobre las mismas parcelas y dice que se
extienden veinte veces. Son estos:

    reflectancia sola sobre ubicacion       +0,003    SUSTITUYE a la linea base
    reflectancia sobre clima                +0,033    SE SUMA a la linea base
    reflectancia+clima sobre ubicacion      +0,063    sustituye, con clima adentro

Las dos primeras no difieren solo en la linea base: difieren en si la reflectancia reemplaza
a la linea base o se agrega a ella. Asi que el rango de veinte veces mezcla dos preguntas y
la comparacion entre lineas base no queda aislada. Un revisor que lea las definiciones lo ve.

LO QUE ESTE SCRIPT MIDE. El par que faltaba, los dos como INCREMENTO y con la misma receta:

    reflectancia sobre ubicacion    R2(coords_elev + landsat) - R2(coords_elev)
    reflectancia sobre clima        R2(ambiental + landsat)   - R2(ambiental)

Los dos salen de `optimismo_conjuntos.csv` (`scripts/163`), que evalua los seis conjuntos
sobre la MISMA particion --- el generador depende de (faceta, draw) y no del conjunto --- asi
que la diferencia entre las dos columnas es la linea base y nada mas.

Con eso, o la escalera de precision espacial se confirma (el clima ubica la parcela a 20 km y
la ubicacion a cero, asi que el incremento sobre clima deberia ser el MAYOR de los dos si la
precision posicional de la linea base es lo que manda) o se cae, y en cualquiera de los dos
casos el manuscrito deja de apoyar su rango en una comparacion de formas distintas.

Salida: `results/tables/margenes_pareados.csv`.

Uso:
    python scripts/169_margenes_pareados.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from biodiv import facetas_paper as FP                                      # noqa: E402

ENTRADA = RAIZ / "results" / "tables" / "optimismo_conjuntos.csv"
SALIDA = RAIZ / "results" / "tables" / "margenes_pareados.csv"

#: El mismo piso de varianza que usan las figuras v4: una respuesta cuya varianza dentro de
#: estrato se desploma da R2 inestables y no informa sobre la linea base.
PISO_SUPRIME = {"isomap2_pa_unified"}

#: Las CUATRO cantidades del 2x2: forma (sustituye / se suma) x linea base (ubicacion /
#: clima). El manuscrito reportaba tres de ellas sin notar que mezclaban las dos dimensiones,
#: y atribuia el rango a la linea base. Con el 2x2 completo se ve cual manda.
PARES = [
    ("sola sobre ubicacion",        "landsat",          "coords_elev", "sustituye"),
    ("sumada a ubicacion",          "coords_elev+lsat", "coords_elev", "incremento"),
    ("sumada a clima",              "amb+lsat",         "ambiental",   "incremento"),
    ("con clima sobre ubicacion",   "amb+lsat",         "coords_elev", "sustituye"),
]

#: Los dos contrastes que separan las dimensiones: el primero mueve la FORMA con la linea base
#: fija, el segundo mueve la LINEA BASE con la forma fija.
CONTRASTES = [
    ("forma, con la linea base fija en ubicacion", "sola sobre ubicacion", "sumada a ubicacion"),
    ("linea base, con la forma fija en incremento", "sumada a ubicacion", "sumada a clima"),
]


def main() -> None:
    c = pd.read_csv(ENTRADA)
    c = c[~c.faceta.isin(PISO_SUPRIME)]
    faltan = {n for _, a, b, _f in PARES for n in (a, b)} - set(c.conjunto)
    assert not faltan, f"faltan conjuntos en {ENTRADA.name}: {faltan}; corre scripts/163"

    # Promedio entre draws primero: el draw es ruido de particion, no una replica biologica.
    t = c.pivot_table(index=["faceta", "estrato"], columns="conjunto",
                      values="R2_bloques", aggfunc="mean")

    forma_de = {nom: f for nom, _c, _s, f in PARES}
    filas, porf = [], {}
    for nom, con, sin, _f in PARES:
        d = (t[con] - t[sin]).rename("margen").reset_index()
        f = d.groupby("faceta").margen.mean()
        porf[nom] = f
        filas.append(dict(
            comparacion=f"reflectancia {nom}", forma=forma_de[nom],
            protocolo="bloques", n_respuestas=len(f),
            margen_mediano=round(float(f.median()), 4),
            margen_p25=round(float(f.quantile(.25)), 4),
            margen_p75=round(float(f.quantile(.75)), 4),
            n_positivas=int((f > 0).sum()),
            **{f"estrato_{e}": round(float(v), 4)
               for e, v in d.groupby("estrato").margen.median().items()}))
    t2 = pd.DataFrame(filas)

    # Los dos contrastes, cada uno moviendo UNA dimension. Es lo que decide si el rango de
    # margenes que el manuscrito reporta viene de la linea base o de la forma.
    cont = []
    for nom, x, y in CONTRASTES:
        a, b = porf[x], porf[y]
        comun = a.index.intersection(b.index)
        w = wilcoxon(a.reindex(comun), b.reindex(comun))
        cont.append(dict(contraste=nom, de=f"reflectancia {x}", a=f"reflectancia {y}",
                         n_respuestas=len(comun),
                         mediana_de=round(float(a.reindex(comun).median()), 4),
                         mediana_a=round(float(b.reindex(comun).median()), 4),
                         wilcoxon_p=round(float(w.pvalue), 4)))
    t3 = pd.DataFrame(cont)
    t2 = pd.concat([t2, t3], ignore_index=True)
    t2["procedencia"] = ("scripts/169_margenes_pareados.py desde optimismo_conjuntos.csv "
                         "(scripts/163); las cuatro cantidades salen de la MISMA particion, "
                         "bloques de 20 km, pool unificado; `forma` dice si la reflectancia "
                         "sustituye a la linea base o se suma a ella")
    t2.to_csv(SALIDA, index=False)

    print(t2[t2.comparacion.notna()][
        ["comparacion", "forma", "margen_mediano", "margen_p25", "margen_p75",
         "n_positivas"]].to_string(index=False))
    print()
    print(t3[["contraste", "mediana_de", "mediana_a", "wilcoxon_p"]].to_string(index=False))
    print(f"\n-> {SALIDA}")


if __name__ == "__main__":
    main()
