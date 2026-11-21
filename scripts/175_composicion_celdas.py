#!/usr/bin/env python3
"""La composicion por red de las celdas que el peldano local puede medir.

ESTA TABLA EXISTE PORQUE UNA CIFRA DE TITULAR NO PUEDE VIVIR EN UN DOCSTRING. La cascada de
pureza estaba medida en la cabecera de `scripts/172_escalera_por_red.py` y el manuscrito la
necesita: sin ella, el cero del peldano a 1 y 2 km se lee como ausencia de senal cuando es
ausencia de una de las dos redes. La regla del repositorio es que ningun numero del `.tex` se
escriba a mano, asi que la cascada pasa a `results/tables/composicion_celdas.csv`.

DOS POBLACIONES, Y NO SE PUEDEN CONFUNDIR. La cascada de 172 esta medida sobre la geometria
del pool completo: cuenta una parcela por estar en el mapa. La poblacion que de verdad entra al
estimando local es mas chica, porque `scripts/172` exige ademas respuesta presente, predictores
finitos en los cuatro conjuntos de la escalera y OOF comun. Las dos cifras hacen falta y dicen
cosas distintas --- la primera es una propiedad del DISENO del muestreo, la segunda describe las
parcelas que produjeron cada numero del manuscrito ---, asi que este script emite las dos y
ninguna columna se llama `usable`:

    composicion_celdas.csv     geometria sobre las 3.102 parcelas del pool
      celdas                   todas las celdas no vacias de la rejilla
      celdas_con_min           las que llegan a MIN_CELDA parcelas EN EL MAPA, que son las
                               unicas que el centrado por celda podria usar --- con dos
                               parcelas el centrado es un espejo
      parcelas_en_celdas       las parcelas que viven en esas celdas

    composicion_efectiva.csv   la poblacion que `escala_por_red.csv` de verdad evaluo, leida
                               de esa tabla y sin recomputar nada: $n$ por estrato y escala,
                               con su rango entre facetas, porque cada faceta descarta parcelas
                               distintas y un solo numero mentiria

Los estratos NO se recalculan aqui: salen de `M172.tramos`, la misma funcion generadora que
`scripts/172` recorre para producir `escala_por_red.csv`. Una version anterior de este script
copiaba sus tres lineas de `bincount` y comparaba contra `PUREZA` por su cuenta, y entonces la
promesa de que las dos tablas hablan de las mismas celdas no la sostenia nada: renombrar un
umbral en 172 dejaba a 175 publicando otro estrato en silencio. Llamar al generador la
convierte en una identidad por construccion.

Una celda "de Parcelas-CL" puede llevar una parcela de Living Trees; las celdas mixtas no entran
en ningun estrato, asi que las dos fracciones no suman uno y eso es deliberado.

No se ajusta ningun modelo: es geometria sobre el pool mas una lectura de un CSV.

Uso:
    python scripts/175_composicion_celdas.py [--radios 1 2 5 10]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from biodiv import bloques as BQ                                            # noqa: E402
from biodiv import facetas_paper as FP                                      # noqa: E402

SALIDA = RAIZ / "results" / "tables" / "composicion_celdas.csv"

#: El peldano cuya poblacion efectiva se resume. Es el que el manuscrito cita por escala, y su
#: nombre sale de `facetas_paper` y no de una cadena local: esa cadena entra en la semilla del
#: bootstrap de `scripts/172`, asi que una copia desactualizada selecciona un marco vacio.
PELDANO = FP.DECIDE

M172 = BQ.importar_script("m172", RAIZ / "scripts" / "172_escalera_por_red.py")
M170 = M172.M170
M = M170.M


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--radios", type=float, nargs="+", default=[1, 2, 5, 10])
    ap.add_argument("--salida", type=Path, default=SALIDA)
    a = ap.parse_args()

    d, _ = M.datos()
    assert "source" in d.columns, "hace falta la columna de red para separar por inventario"
    xy = d[["X_m", "Y_m"]].to_numpy(float)
    es_pcl = (d.source.to_numpy() == "parcelas_cl")
    lat = d["lat"].to_numpy(float)

    proc = (f"scripts/175_composicion_celdas.py sobre el pool de {len(d)} parcelas, "
            f"MIN_CELDA={M170.MIN_CELDA}, pureza {M172.PUREZA}")

    def fila(escala, radio, cel, estratos) -> dict:
        """Una fila de la cascada, con las columnas de pureza solo donde hay estratos.

        El tramo global llega con un solo estrato (`todas`) porque centrar por celda degenera
        en centrar por la media del pool, asi que sus cuatro columnas de pureza van vacias y no
        a cero: cero afirmaria que no hay ninguna celda pura, y la pregunta no se plantea.
        """
        m = estratos["todas"]
        col = {"escala": escala, "radio_km": radio,
               "celdas": int(len(np.unique(cel))), "celdas_con_min": int(len(np.unique(cel[m]))),
               "parcelas_en_celdas": int(m.sum()),
               "frac_parcelas_cl": float(es_pcl[m].mean()),
               "n_parcelas_cl": int(es_pcl[m].sum()),
               "n_living_trees": int((~es_pcl[m]).sum())}
        # Las cuatro columnas de pureza van agrupadas por recuento y no por red --- celdas,
        # celdas, parcelas, parcelas --- porque ese es el orden con el que se publico la tabla
        # y el orden de columnas de un CSV es parte de su contrato con el manuscrito.
        puras = {n: estratos.get(k) for k, n in [("parcelas_cl", "pcl"), ("living_trees", "lt")]}
        return (col
                | {f"celdas_puras_{n}": len(np.unique(cel[e])) if e is not None else np.nan
                   for n, e in puras.items()}
                | {f"parcelas_puras_{n}": int(e.sum()) if e is not None else np.nan
                   for n, e in puras.items()}
                | {"lat_min": float(lat[m].min()), "lat_max": float(lat[m].max())})

    # `usable` es todo el pool: esta tabla describe la GEOMETRIA del muestreo, y la poblacion
    # efectiva de cada faceta va en la segunda tabla, leida de `escala_por_red.csv`.
    todo = np.ones(len(d), bool)
    cache = {r: M170.celdas(xy, r * 1_000.0) for r in a.radios}
    filas = [fila("global" if esc == "global" else f"{radio:g} km",
                  np.nan if esc == "global" else float(radio), cel, estratos)
             for esc, radio, cel, estratos in M172.tramos(xy, a.radios, todo, es_pcl, cache)]

    t = pd.DataFrame(filas)
    t["procedencia"] = proc

    # La poblacion EFECTIVA no se recomputa: ya esta en la columna `n` de `escala_por_red.csv`,
    # una fila por (faceta, peldano, escala, estrato). Se resume por escala y estrato con la
    # mediana y el rango entre facetas, porque cada faceta descarta parcelas distintas.
    por_red = pd.read_csv(RAIZ / "results" / "tables" / "escala_por_red.csv")
    pel = por_red[por_red.peldano == PELDANO]
    assert not pel.empty, f"no hay filas del peldano {PELDANO!r} en escala_por_red.csv"
    ef = (pel.groupby(["escala", "estrato"])
          .agg(n_facetas=("faceta", "size"), n_mediano=("n", "median"),
               n_min=("n", "min"), n_max=("n", "max"),
               celdas_medianas=("n_celdas", "median")).reset_index())
    # La fraccion se calcula contra `todas` A LA MISMA ESCALA: es la cuota de parcelas
    # evaluadas que viven en celdas puras de esa red, no la cuota de parcelas de esa red.
    todas = ef[ef.estrato == "todas"].set_index("escala").n_mediano
    ef["frac_de_todas"] = ef.n_mediano / ef.escala.map(todas)
    ef["procedencia"] = (f"scripts/175_composicion_celdas.py desde escala_por_red.csv, "
                         f"peldano {PELDANO!r}; poblacion efectiva, no geometrica")

    a.salida.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.salida, index=False)
    salida_ef = a.salida.with_name("composicion_efectiva.csv")
    ef.to_csv(salida_ef, index=False)
    print("GEOMETRIA (pool completo)")
    print(t.drop(columns="procedencia").to_string(index=False))
    print("\nPOBLACION EFECTIVA (la que escala_por_red.csv evaluo)")
    print(ef.drop(columns="procedencia").round(3).to_string(index=False))
    print(f"\n-> {a.salida}\n-> {salida_ef}")


if __name__ == "__main__":
    main()
