#!/usr/bin/env python3
"""Los peldanos de la escalera anidada, globales y dentro de vecindarios.

`scripts/170_escala_local.py` deja un R2 por faceta, conjunto, draw y escala. Aqui se leen
esas filas y se calculan las DIFERENCIAS que contestan preguntas de aporte, no de sustitucion.
Importa la distincion: `ambiental` no lleva lon/lat, asi que `ambiental` menos `coords_elev`
mide que pasa si se REEMPLAZA la posicion por el ambiente. Los conjuntos de aqui estan
anidados --- cada uno contiene al anterior --- asi que la diferencia es el bloque que se
agrego y nada mas.

Los cuatro peldanos:

    clima sobre ubicacion        coords_elev+amb    - coords_elev
    sensor sobre ubicacion       coords_elev+gm     - coords_elev
    sensor sobre ubicacion+clima coords_elev+amb+gm - coords_elev+amb
    clima dado el sensor         coords_elev+amb+gm - coords_elev+gm

El tercero decide si el aporte local de la reflectancia es un hallazgo o un artefacto de usar
coordenadas como nulo: si desaparece al poner el clima, lo que la reflectancia aportaba era
clima. El cuarto es su espejo y dice si el clima merece seguir en la historia.

El emparejamiento es por faceta y draw: las particiones las fija `M.semilla(faceta, draw)`, que
no depende del conjunto, asi que las dos columnas de una resta comparten fold. El signo se
cuenta sobre facetas (mediana entre draws) y el p es un Wilcoxon de rangos con signo sobre esas
16 facetas, que es el test pareado sin supuesto de normalidad.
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

ENTRADA = RAIZ / "results" / "tables" / "escala_local.csv"
SALIDA = RAIZ / "results" / "tables" / "escala_anidada.csv"

PELDANOS = [
    ("clima sobre ubicacion",        "coords_elev+amb",    "coords_elev"),
    ("sensor sobre ubicacion",       "coords_elev+gm",     "coords_elev"),
    ("sensor sobre ubicacion+clima", "coords_elev+amb+gm", "coords_elev+amb"),
    ("clima dado el sensor",         "coords_elev+amb+gm", "coords_elev+gm"),
]

FAMILIA_DE = {f: n for n, fs in FP.FAMILIAS for f in fs}


def main() -> None:
    t = pd.read_csv(ENTRADA)
    t["escala_km"] = np.where(t.escala == "global", "global",
                              t.radio_km.map(lambda r: f"{r:g} km"))
    # Mediana entre draws: el draw solo cambia la particion, no la pregunta.
    m = (t.groupby(["faceta", "conjunto", "escala_km"], as_index=False)
          .R2.median())
    ancho = m.pivot_table(index=["faceta", "escala_km"], columns="conjunto", values="R2")

    orden = ["global", "1 km", "2 km", "5 km", "10 km"]
    filas = []
    for nombre, con, sin in PELDANOS:
        assert con in ancho.columns and sin in ancho.columns, (con, sin)
        for esc in orden:
            sub = ancho.xs(esc, level="escala_km")[[con, sin]].dropna()
            d = (sub[con] - sub[sin]).reindex([f for f in FP.ORDEN if f in sub.index])
            d = d.dropna()
            if d.empty:
                continue
            p = (float(wilcoxon(d.to_numpy(), alternative="two-sided").pvalue)
                 if len(d) >= 6 and np.ptp(d.to_numpy()) > 0 else np.nan)
            filas.append(dict(peldano=nombre, con=con, sin=sin, escala=esc,
                              n_facetas=int(len(d)), delta_mediano=float(d.median()),
                              delta_medio=float(d.mean()), delta_min=float(d.min()),
                              delta_max=float(d.max()), positivas=int((d > 0).sum()),
                              p_wilcoxon=p,
                              detalle=";".join(f"{k}={v:.4f}" for k, v in d.items())))
    s = pd.DataFrame(filas)
    s["procedencia"] = ("scripts/171_escalera_anidada.py sobre results/tables/escala_local.csv; "
                        "mediana entre 3 draws, Wilcoxon pareado entre facetas")
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(SALIDA, index=False)

    print(f"-> {SALIDA}\n")
    for nombre, _c, _s in PELDANOS:
        sub = s[s.peldano == nombre].set_index("escala")
        print(f"{nombre.upper()}")
        print(sub.reindex([o for o in orden if o in sub.index])[
            ["delta_mediano", "delta_min", "delta_max", "positivas", "n_facetas",
             "p_wilcoxon"]].round(4).to_string())
        print()

    # Por familia, solo el peldano que decide.
    nom = "sensor sobre ubicacion+clima"
    con, sin = [(c, x) for n, c, x in PELDANOS if n == nom][0]
    print(f"{nom.upper()}, POR FAMILIA (delta mediano entre facetas de la familia)")
    for esc in orden:
        sub = ancho.xs(esc, level="escala_km")[[con, sin]].dropna()
        d = (sub[con] - sub[sin]).rename("d").to_frame()
        d["familia"] = [FAMILIA_DE.get(f, "?") for f in d.index]
        g = d.groupby("familia").d.median()
        print(f"  {esc:>6s}  " + "  ".join(
            f"{k.split()[0][:12]:>12s} {v:+.3f}" for k, v in g.items()))


if __name__ == "__main__":
    main()
