#!/usr/bin/env python3
"""Tabla 1: que tan bien ubica cada bloque de predictores a su propia parcela.

El numero suelto no se interpreta --20 km puede ser mucho o poco--, asi que la tabla trae dos
referencias que acotan la escala por arriba y por abajo:

    piso       distancia a la parcela de ENTRENAMIENTO mas cercana bajo los mismos pliegues.
               Un bosque aleatorio no ubica una parcela mas cerca que el ejemplo mas cercano
               que vio: es cota inferior del error, no una eleccion de diseno.
    centroide  predecir siempre el centro del entrenamiento, o sea el error sin informacion.

Normalizar por el piso es lo que permite comparar Chile con el global, cuyos dominios difieren
en un orden de magnitud. Los numeros globales los produjo la otra maquina con el mismo diseno
--salida registrada en `geolocalizacion_inversa_global.csv` con su procedencia-- y no se
escriben a mano en ningun lado.

Uso:
    python scripts/144_tabla_geolocalizacion.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
FILAS = [("piso_vecino", r"Nearest training plot \textit{(floor)}"),
         ("clima", "Climate and topography"),
         ("gm_clima_topo", "Reflectance, climate and topography"),
         ("gm", "Reflectance alone"),
         ("centroide", r"Training centroid \textit{(no information)}")]


def lado(d: pd.DataFrame, esquema: str) -> pd.DataFrame:
    return d[d.esquema == esquema].drop_duplicates("stack").set_index("stack")


def celda(r: pd.Series | None, piso: float) -> tuple[str, str]:
    if r is None:
        return "---", "---"
    p90 = "---" if pd.isna(r.p90_km) else f"{r.p90_km:,.0f}"
    return f"{r.mediana_km:,.0f}", f"{r.mediana_km / piso:.1f}" + r"$\times$"


def main() -> None:
    ch = lado(pd.read_csv(TAB / "geolocalizacion_inversa.csv"), "bloques_20km")
    gl = lado(pd.read_csv(TAB / "geolocalizacion_inversa_global.csv"), "bloques_100km")
    p_ch, p_gl = ch.loc["piso_vecino"].mediana_km, gl.loc["piso_vecino"].mediana_km

    out = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
           r"\caption{\textbf{Where each block of predictors places the plot it describes.} "
           r"Median great-circle error of a random forest trained to predict a plot's own "
           r"position, under the same spatial block cross-validation used throughout. The "
           r"floor is the distance to the nearest training plot, which no model can beat; the "
           r"centroid is the error with no information. Normalising by the floor makes the two "
           r"extents comparable although their domains differ by an order of magnitude: "
           r"climate sits at 2--3 floors in both, reflectance at 15--17.}",
           r"\label{tab:geoloc}",
           r"\begin{tabular}{lrrrr}", r"\toprule",
           r"& \multicolumn{2}{c}{Chile (20\,km blocks)} & "
           r"\multicolumn{2}{c}{Global (100\,km blocks)} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
           r"Predictors & Median (km) & vs floor & Median (km) & vs floor \\", r"\midrule"]
    for k, lab in FILAS:
        a = celda(ch.loc[k] if k in ch.index else None, p_ch)
        b = celda(gl.loc[k] if k in gl.index else None, p_gl)
        out.append(f"{lab} & {a[0]} & {a[1]} & {b[0]} & {b[1]} " + r"\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "T1_geolocalizacion.tex").write_text("\n".join(out) + "\n")
    print(f"-> {TAB / 'T1_geolocalizacion.tex'}")
    for k, lab in FILAS:
        if k in ch.index and k in gl.index:
            print(f"  {lab[:38]:40s} Chile {ch.loc[k].mediana_km/p_ch:5.1f}x   "
                  f"Global {gl.loc[k].mediana_km/p_gl:5.1f}x")


if __name__ == "__main__":
    main()
