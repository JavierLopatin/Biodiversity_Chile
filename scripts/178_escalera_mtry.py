#!/usr/bin/env python3
"""La escalera anidada con `max_features` ajustado por conjunto, y su control fijo.

POR QUE EXISTE. `scripts/170_escala_local.py` ajusta todos los conjuntos con
`max_features=0.33`. Los conjuntos de la escalera no tienen el mismo numero de columnas:
`coords_elev` lleva tres y `coords_elev+amb` lleva mas de treinta. Con una fraccion fija, al
agregar un bloque baja la probabilidad de que longitud y latitud sean candidatas en una
particion, asi que un incremento entre conjuntos anidados mezcla dos cosas: lo que el bloque
aporta y lo que la posicion pierde por dilucion. Un bosque no es monotono en conjuntos
anidados.

Medido el 2026-11-17 con `max_features=1.0`, en Chile y en sPlotOpen:
    el peldano decisivo (sensor sobre posicion+clima) NO se mueve: +0.017 -> +0.018
    sensor sobre posicion se duplica: +0.026 -> +0.059, 16 de 16
    clima dado el sensor desaparece: +0.013 (13/16) -> -0.008 (6/16)
Asi que ``clima y reflectancia aportan lo mismo sobre la posicion'' y ``cada bloque sobrevive
al otro'' son propiedades de la configuracion y no de los predictores.

QUE HACE. Reemplaza `M.oof` de `scripts/155` --- sin tocar ese archivo ni `scripts/170` --- por
una version que elige `max_features` dentro de cada fold externo, con una validacion interna
por BLOQUES sobre las parcelas de entrenamiento de ese fold. Bloques y no out-of-bag: el error
out-of-bag de una muestra agrupada premia la interpolacion entre vecinas, que es el sesgo que
este paper mide. La particion externa es identica a la de `scripts/170`: el generador de
(faceta, draw) se consume igual y la particion interna usa otro generador.

    --max-features tune    rejilla GRID, eleccion por fold externo (por defecto)
    --max-features 1.0     valor fijo; reproduce el control del 2026-11-17

Salidas:
    results/tables/escala_local_{sufijo}.csv       mismo esquema que escala_local.csv
    results/tables/escala_anidada_{sufijo}.csv     los peldanos, via scripts/171
    results/tables/escala_mtry_elegido_{sufijo}.csv   que valor se eligio, por conjunto
    results/tables/escala_por_red_{sufijo}.csv     con --por-red: scripts/172 con el mismo ajuste
    results/tables/calibracion_{inyeccion,umbral}_{sufijo}.csv   con --calibracion: scripts/173

Uso:
    python scripts/178_escalera_mtry.py [--max-features tune] [--draws 3]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

RAIZ = Path(__file__).resolve().parents[1]
TABLAS = RAIZ / "results" / "tables"
GRID = (0.15, 0.33, 0.6, 1.0)
ARBOLES_INTERNOS, K_INTERNO = 100, 3
ESCALERA = ["coords_elev", "coords_elev+amb", "coords_elev+gm", "coords_elev+amb+gm"]
REGISTRO: list[dict] = []


def _importar(nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / "scripts" / f"{nombre}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _rf(mf: float, arboles: int, jobs: int) -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=arboles, min_samples_leaf=2, max_features=mf,
                                 n_jobs=jobs, random_state=0)


def elegir(X, y, bloque, jobs: int, seed: int) -> tuple[float, np.ndarray]:
    """El `max_features` de menor error en una validacion interna por bloques."""
    ub = pd.unique(bloque)
    rng = np.random.default_rng(seed)
    interno = pd.Series(bloque).map(dict(zip(ub, rng.permutation(len(ub)) % K_INTERNO))).to_numpy()
    sse = np.zeros(len(GRID))
    for g in range(K_INTERNO):
        te = interno == g
        if te.sum() == 0 or (~te).sum() < 50:
            continue
        for i, mf in enumerate(GRID):
            p = _rf(mf, ARBOLES_INTERNOS, jobs).fit(X[~te], y[~te]).predict(X[te])
            sse[i] += float(((p - y[te]) ** 2).sum())
    return GRID[int(np.argmin(sse))], sse


def hacer_oof(max_features):
    def oof(X, y, bloque, rng, jobs, protocolo) -> np.ndarray:
        # Las dos primeras ramas son las de `scripts/155.oof`, letra por letra: la particion
        # externa tiene que salir identica a la de `scripts/170`.
        if protocolo == "aleatorio":
            fold = rng.integers(0, 5, len(y))
        else:
            bl = pd.unique(bloque)
            fold = pd.Series(bloque).map(dict(zip(bl, rng.permutation(len(bl)) % 5))).to_numpy()
        pred = np.full(len(y), np.nan)
        for f in range(5):
            te = fold == f
            if te.sum() == 0 or (~te).sum() < 50:
                continue
            if max_features == "tune":
                mf, sse = elegir(X[~te], y[~te], np.asarray(bloque)[~te], jobs, seed=f)
                REGISTRO.append(dict(n_predictores=X.shape[1], fold=f, max_features=mf,
                                     **{f"sse_{g}": s for g, s in zip(GRID, sse)}))
            else:
                mf = float(max_features)
            pred[te] = _rf(mf, 300, jobs).fit(X[~te], y[~te]).predict(X[te])
        return pred
    return oof


def _sin(M, fuera: list[str]) -> None:
    """Saca predictores de `M.datos()`, y con eso de todos los conjuntos de la escalera."""
    if not fuera:
        return
    datos = M.datos

    def sin():
        d, pred = datos()
        falta = sorted(set(fuera) - set(pred))
        assert not falta, f"no estan entre los predictores: {falta}"
        return d, [c for c in pred if c not in fuera]
    M.datos = sin


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-features", default="tune")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--sufijo", default=None)
    ap.add_argument("--sin", nargs="+", default=[],
                    help="predictores que se sacan de todos los conjuntos, p. ej. gm_count")
    ap.add_argument("--por-red", action="store_true",
                    help="corre scripts/172 (un p por faceta, por red) en vez de 170 y 171")
    ap.add_argument("--figuras", action="store_true",
                    help="corre scripts/174 sobre las tablas de este sufijo")
    ap.add_argument("--atenuacion", action="store_true",
                    help="corre scripts/176 sobre el umbral y la escalera de este sufijo")
    ap.add_argument("--calibracion", action="store_true",
                    help="corre scripts/173 (inyeccion de senal) con el mismo ajuste")
    a, resto = ap.parse_known_args()
    assert a.calibracion or not resto, f"argumentos sin uso: {resto}"
    suf = a.sufijo or ("tuned" if a.max_features == "tune" else f"mtry{a.max_features}")
    if a.figuras:
        # scripts/174 lee y escribe con nombres fijos. Se le presta una carpeta con las tablas
        # de este sufijo bajo los nombres que espera, y las figuras salen con el sufijo.
        import shutil
        import tempfile
        m174 = _importar("174_figuras_escalera")
        guardar = m174.fg.save_figure
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for n in ("escala_por_red", "calibracion_umbral"):
                shutil.copy(TABLAS / f"{n}_{suf}.csv", tmp / f"{n}.csv")
            m174.TABLAS = tmp
            m174.fg.save_figure = lambda fig, name, *x, **k: guardar(fig, f"{name}_{suf}", *x, **k)
            try:
                m174.main()
            finally:
                m174.fg.save_figure = guardar
            shutil.copy(tmp / "escalera_figura.csv", TABLAS / f"escalera_figura_{suf}.csv")
        return
    if a.atenuacion:
        # scripts/176 no ajusta nada: lee el umbral y la escalera. Se le dan los de este sufijo.
        m176 = _importar("176_atenuacion")
        leer = pd.read_csv
        cambio = {"calibracion_umbral.csv": f"calibracion_umbral_{suf}.csv",
                  "escala_por_red.csv": f"escala_por_red_{suf}.csv"}
        m176.pd.read_csv = lambda p, *x, **k: leer(
            Path(p).with_name(cambio.get(Path(p).name, Path(p).name)), *x, **k)
        # 176 escribe los supervivientes con nombre fijo: se guarda el de la corrida
        # principal, se deja correr, y el nuevo pasa a llevar el sufijo.
        fijo = TABLAS / "calibracion_supervivientes.csv"
        previo = fijo.read_bytes() if fijo.exists() else None
        try:
            sys.argv = [sys.argv[0], "--salida", str(TABLAS / f"calibracion_atenuacion_{suf}.csv")]
            m176.main()
            fijo.replace(TABLAS / f"calibracion_supervivientes_{suf}.csv")
        finally:
            m176.pd.read_csv = leer
            if previo is not None:
                fijo.write_bytes(previo)
        return
    if a.calibracion:
        # La calibracion describe al estimador solo si lo ajusta igual que la escalera.
        m173 = _importar("173_calibracion_inyeccion")
        m173.M.oof = m173.M172.M.oof = hacer_oof(a.max_features)
        sys.argv = [sys.argv[0], "--jobs", str(a.jobs),
                    "--salida", str(TABLAS / f"calibracion_inyeccion_{suf}.csv"),
                    "--salida-umbral", str(TABLAS / f"calibracion_umbral_{suf}.csv"),
                    *resto]      # p. ej. --rhos 0 0.10 0.15 --draws-alt 60
        m173.main()
        return
    if a.por_red:
        m172 = _importar("172_escalera_por_red")
        m172.M.oof = hacer_oof(a.max_features)
        _sin(m172.M, a.sin)
        sys.argv = [sys.argv[0], "--draws", str(a.draws), "--jobs", str(a.jobs),
                    "--salida", str(TABLAS / f"escala_por_red_{suf}.csv")]
        m172.main()
        return
    local, anidada = TABLAS / f"escala_local_{suf}.csv", TABLAS / f"escala_anidada_{suf}.csv"

    m170 = _importar("170_escala_local")
    m170.M.oof = hacer_oof(a.max_features)
    _sin(m170.M, a.sin)
    sys.argv = [sys.argv[0], "--draws", str(a.draws), "--jobs", str(a.jobs),
                "--conjuntos", *ESCALERA, "--salida", str(local)]
    m170.main()

    t = pd.read_csv(local)
    t["procedencia"] = (t.procedencia.astype(str)
                        + f"; scripts/178_escalera_mtry.py, max_features={a.max_features}"
                        + (f", rejilla {GRID}, {K_INTERNO} folds internos por bloques"
                           if a.max_features == "tune" else ""))
    t.to_csv(local, index=False)

    if REGISTRO:
        r = pd.DataFrame(REGISTRO)
        r.to_csv(TABLAS / f"escala_mtry_elegido_{suf}.csv", index=False)
        print("\nmax_features elegido, por numero de predictores del conjunto (conteo de folds):")
        print(r.groupby(["n_predictores", "max_features"]).size().unstack(fill_value=0).to_string())

    m171 = _importar("171_escalera_anidada")
    m171.ENTRADA, m171.SALIDA = local, anidada
    m171.main()


if __name__ == "__main__":
    main()
