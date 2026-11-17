#!/usr/bin/env python3
"""Trae las tablas de Biodiversity_Global que el paper usa, y anota de que commit salieron.

Los dos repos siguen separados (decision del 2026-11-17). Lo que no puede seguir es copiar
tablas a mano: una copia sin procedencia no se puede distinguir de una copia vieja. Este
script es la unica via por la que una tabla global entra a `results/tables/`.

Lee cada archivo con `git show <ref>:<ruta>` y no del directorio de trabajo, asi que lo que
llega es exactamente lo que esta en ese commit, aunque el otro repo tenga cambios sin guardar.

    results/tables/<archivo>                    la tabla, con el mismo nombre
    results/tables/tablas_globales_origen.csv   archivo, commit, fecha del commit, sha256

Para sumar una tabla: agregarla a TABLAS y volver a correr.

Uso:
    python scripts/180_traer_tablas_globales.py [--repo ../Biodiversity_Global] [--ref origin/main]
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DESTINO = RAIZ / "results" / "tables"
TABLAS = [
    "results/tables/escala_local_global_tuned.csv",
    "results/tables/escala_anidada_global_tuned.csv",
    "results/tables/escala_mtry_elegido_global_tuned.csv",
    "results/tables/escala_local_global.csv",
    "results/tables/escala_anidada_global.csv",
    "results/tables/escala_local_global_mtry1.csv",
    "results/tables/escala_anidada_global_mtry1.csv",
    "results/tables/composicion_celdas_global.csv",
    "results/tables/composicion_celdas_global_facetas.csv",
]


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True).stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=RAIZ.parent / "Biodiversity_Global")
    ap.add_argument("--ref", default="origin/main")
    a = ap.parse_args()

    commit = git(a.repo, "rev-parse", a.ref).decode().strip()
    fecha = git(a.repo, "show", "-s", "--format=%cI", commit).decode().strip()
    filas = []
    for ruta in TABLAS:
        datos = git(a.repo, "show", f"{commit}:{ruta}")
        (DESTINO / Path(ruta).name).write_bytes(datos)
        filas.append(dict(archivo=Path(ruta).name, ruta_origen=ruta, commit=commit,
                          fecha_commit=fecha, sha256=hashlib.sha256(datos).hexdigest()))
    t = pd.DataFrame(filas)
    t.to_csv(DESTINO / "tablas_globales_origen.csv", index=False)
    print(f"{len(t)} tablas desde {a.repo.name}@{commit[:7]} ({fecha})")
    print(t[["archivo", "sha256"]].assign(sha256=t.sha256.str[:12]).to_string(index=False))


if __name__ == "__main__":
    main()
