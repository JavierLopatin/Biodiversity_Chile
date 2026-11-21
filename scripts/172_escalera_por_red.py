#!/usr/bin/env python3
"""Los peldanos de la escalera con un $p$ por faceta, y separados por red de muestreo.

Dos arreglos a `scripts/170_escala_local.py`, en una sola corrida porque comparten el OOF.

PRIMERO: LA ESCALA ESTABA CONFUNDIDA CON LA RED. Las celdas con al menos `MIN_CELDA` parcelas
no son una muestra del pais. Medido sobre el pool de 3.102 parcelas (2.020 Living Trees, 1.082
Parcelas-CL):

    celdas de  1 km    630 parcelas, 110 celdas,  99,5 % Parcelas-CL, lat -36,2 a -31,3
    celdas de  2 km    811 parcelas, 125 celdas,  96,3 % Parcelas-CL
    celdas de  5 km  1.266 parcelas, 198 celdas,  71,0 % Parcelas-CL
    celdas de 10 km  2.013 parcelas, 325 celdas,  50,0 % Parcelas-CL, latitud completa

Esa tabla esta medida sobre el pool completo de 3.102 parcelas. Los estratos que este script
usa son mas chicos, porque cada faceta descarta las parcelas sin respuesta: los $n$ reales van
en la tabla de salida, columna por columna, y no se parecen a los de arriba.

Asi que el peldano de 1 km no dice "Chile a 1 km" sino "Parcelas-CL en Chile central", y las
dos redes no son intercambiables para esta pregunta: la linea base de coordenadas de
Parcelas-CL ES interpolacion local --- B-LOO, riqueza 0,691 a -0,261 con buffer de 80 km ---
mientras la de Living Trees es el gradiente latitudinal, que el buffer no toca (0,332 a 0,267).
Dentro de un vecindario de Parcelas-CL el modelo de posicion sola es anormalmente fuerte, asi
que cualquier incremento sobre el se hunde por una razon que no tiene que ver con la escala.
Aqui el R2 local se calcula tres veces sobre las MISMAS predicciones: en todas las celdas, en
las de Parcelas-CL y en las de Living Trees. Si el incremento aparece en las dos redes por
separado, la escala no es un alias de la red.

SEGUNDO: NO HABIA UN $p$ POR FACETA. `scripts/171` resume con un Wilcoxon ENTRE facetas, que
contesta "el peldano es positivo en general" y no "este peldano es positivo para LCBD". Las
cifras que la historia quiere citar son justamente por faceta, y con 16 facetas por 5 escalas
por 4 peldanos hay 320 contrastes: sin correccion, encontrar un +0,09 no significa nada.

El test es el de `scripts/118_significancia_margen.py`, con el centrado por banda de latitud
reemplazado por el centrado por celda. Para cada parcela, observado y predicho centrados por
su celda; de ahi e2 y oc2; de ahi la suma por BLOQUE de validacion cruzada; y el bootstrap
remuestrea bloques, no parcelas. Las dos rejillas son `floor(coord / lado)` sobre la misma
proyeccion y 20 km es multiplo de 1, 2, 5 y 10, asi que cada celda cae completa dentro de un
bloque y remuestrear bloques remuestrea celdas enteras.

El estimando es exactamente la diferencia de R2 locales, porque el denominador es el mismo:

    peldano = [ sum_i e2_sin,i - sum_i e2_con,i ] / sum_i oc_i^2

LA FAMILIA DE CORRECCION, declarada porque mueve cifras de titular. La escala no estaba fijada
de antemano --- se eligio despues de ver la tabla de `scripts/170` ---, asi que la familia
honesta para el peldano que decide es faceta x escala, 16 x 5 = 80 pruebas. Se reportan las dos:

    q_delta        BH sobre las pruebas del peldano en ese estrato (16 facetas x 5 escalas)
    q_delta_esc    BH sobre las 16 facetas de ese peldano, a esa escala y en ese estrato

El estrato entra en la identidad de la familia y no se junta con `todas`, que son las mismas
parcelas: BH sobre pruebas anidadas no controla ninguna tasa interpretable.

La primera es la que el texto debe citar mientras la escala siga siendo un hallazgo y no una
hipotesis previa. Las dos estan a una linea de distancia en el codigo.

La maquinaria --- bootstrap pareado, BH, semilla por prueba, centrado por grupo --- vive en
`src/biodiv/bloques.py` y no aqui, porque era la segunda copia de la inferencia sobre la que se
apoyan todos los asteriscos del paper. Lo que SI es de este script es la reduccion que produce
las sumas por bloque, porque ahi esta la pregunta: `118` centra por banda de latitud y promedia
entre semillas leyendo un CSV; aqui se centra por celda de la rejilla y se promedia entre draws
sobre arreglos en memoria. `scripts/118` conserva por ahora sus propias copias: unificarlo
exige rehacer `significancia_margen.csv` y comprobar que sale igual.

Lo que el bootstrap NO cubre, igual que en 118: mantiene fijas las predicciones out-of-fold, asi
que mide incertidumbre sobre la MUESTRA de parcelas, no sobre la particion ni sobre la semilla
del bosque. Los e2 se promedian entre draws antes de sumar por bloque, que es lo mismo que
promediar los R2 porque el denominador no depende del draw.

Salida: `results/tables/escala_por_red.csv`.

Uso:
    python scripts/172_escalera_por_red.py [--draws 3] [--n-boot 5000] [--jobs 0]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from biodiv import bloques as BQ                                            # noqa: E402
from biodiv import cv as CV                                                 # noqa: E402
from biodiv import facetas_paper as FP                                      # noqa: E402

DERIVED = RAIZ / "data" / "derived"
SALIDA = RAIZ / "results" / "tables" / "escala_por_red.csv"

#: Pureza para rotular una celda por red: con 0,8 una celda "de Parcelas-CL" puede tener una
#: parcela de Living Trees, que es lo que pasa en las 22 celdas mixtas de 5 km. Rotular por
#: mayoria simple mezclaria celdas mitad y mitad en los dos estratos a la vez.
PUREZA = 0.8

M170 = BQ.importar_script("m170", RAIZ / "scripts" / "170_escala_local.py")
M = M170.M


def celdas_grandes(cel: np.ndarray, m: np.ndarray | None = None) -> np.ndarray:
    """Parcelas de `m` que caen en celdas con al menos `MIN_CELDA` parcelas DE `m`.

    El recuento va sobre la poblacion efectiva y no sobre la geometrica. En el primer borrador
    de ESTE script se contaba sobre todas las parcelas de la celda y se filtraba despues por
    respuesta ausente y por OOF comun, asi que una celda con tres parcelas en el mapa podia
    llegar al centrado con dos --- y con dos el centrado es un espejo: los residuos son +d/2 y
    -d/2, el R2 local queda decidido por un solo contraste y la salvaguarda de `MIN_CELDA` no
    sirve de nada. (`scripts/170` nunca tuvo ese defecto en su estimador: filtra los no finitos
    antes de contar. El unico sitio donde cuenta sobre el pool completo es su diagnostico
    impreso, que por eso no coincide con los $n$ de su propia tabla.)

    Sin `m` cuenta sobre todo, que es lo que quiere quien solo necesita "parcelas en celdas con
    suficientes vecinas".
    """
    if m is None:
        m = np.ones(len(cel), bool)
    out = np.zeros(len(cel), bool)
    donde = np.flatnonzero(m)
    # numpy devuelve (valores, inverse, counts) en ese orden fijo, sea cual sea el orden de
    # los kwargs; se escriben en el mismo orden para que el desempaquetado no parezca un error.
    _, inv, cnt = np.unique(cel[donde], return_inverse=True, return_counts=True)
    out[donde] = cnt[inv] >= M170.MIN_CELDA
    return out


def tramos(xy: np.ndarray, radios: list[float], usable: np.ndarray, es_pcl: np.ndarray,
           cache: dict[float, np.ndarray]):
    """Los tramos de la medicion: el global y uno por radio, con sus estratos por red.

    El caso global es una celda unica, asi que centrar por celda degenera en centrar por la
    media del pool --- que es lo que el manuscrito reporta --- y no hace falta una rama
    distinta en el cuerpo del bucle. Los estratos de los tramos locales son conjuntos de
    CELDAS enteras, no de parcelas, asi que la composicion de una celda no cambia al filtrar un
    estrato y no hay que recontar.

    `esc` y `radio` se emiten crudos (`"global"` / `np.nan`, `"local"` / el radio) y no como
    etiqueta de presentacion, porque `BQ.semilla_prueba` los hashea: cambiarlos por su rotulo
    re-sortea todos los bootstrap y mueve todos los $p$ sin tocar un estimador.
    """
    yield "global", np.nan, np.zeros(len(xy), np.int64), {"todas": usable}
    for r in radios:
        cel = cache[r]
        base = celdas_grandes(cel, usable)
        # La pureza por celda, sin diccionarios ni bucles de Python: `bincount` sobre indices
        # contiguos da la fraccion de Parcelas-CL de cada celda, y las dos mascaras salen de
        # comparar esa fraccion con el umbral. Comprobado identico a la version con `groupby`.
        inv = BQ.reindexar(cel[base])
        frac = np.bincount(inv, weights=es_pcl[base].astype(float)) / np.bincount(inv)
        pcl = np.zeros(len(xy), bool)
        lt = np.zeros(len(xy), bool)
        pcl[base] = frac[inv] >= PUREZA
        lt[base] = frac[inv] <= 1 - PUREZA
        yield "local", r, cel, {"todas": base, "parcelas_cl": pcl, "living_trees": lt}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--radios", type=float, nargs="+", default=[1, 2, 5, 10])
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--facetas", type=int, default=0)
    ap.add_argument("--salida", type=Path, default=SALIDA)
    a = ap.parse_args()
    if a.jobs == 0:
        a.jobs = max(1, (os.cpu_count() or 2) - 1)

    d, pred = M.datos()
    tam = pd.read_parquet(DERIVED / "plots_unified.parquet",
                          columns=["PlotObservationID", "PlotSize_m2"])
    d = d.merge(tam, on="PlotObservationID", how="left")
    assert d.PlotSize_m2.notna().all(), "hay parcelas sin area"
    d["log_area"] = np.log10(d.PlotSize_m2.to_numpy(float))
    assert "source" in d.columns, "hace falta la columna de red para separar por inventario"

    xy = d[["X_m", "Y_m"]].to_numpy(float)
    # La clave de bloque sale de `biodiv.cv`, que es la que definio los folds con que se
    # entrenaron los modelos. Escribirla a mano otra vez arriesgaba usar `X`/`Y` en vez de
    # `X_m`/`Y_m`, y el porque de esa eleccion solo esta documentado alli.
    bloque = CV.add_block_key(d, M.BLOQUE_M / 1000.0, xcol="X_m", ycol="Y_m").to_numpy()
    es_pcl = (d.source.to_numpy() == "parcelas_cl")
    for r in a.radios:
        assert abs(M.BLOQUE_M % (r * 1000.0)) < 1e-6, (
            f"celdas de {r} km no encajan en bloques de {M.BLOQUE_M / 1000:g} km: el bootstrap "
            "por bloques dejaria de remuestrear celdas enteras")
    # Las celdas dependen del radio y no de la faceta: una vez cada una, no una por faceta.
    celdas_de = {r: M170.celdas(xy, r * 1000.0) for r in a.radios}

    cj = {k: v for k, v in M170.conjuntos(pred).items() if k in FP.ESCALERA}
    assert len(cj) == len(FP.ESCALERA), sorted(set(FP.ESCALERA) - set(cj))
    hay = [f for f in FP.ORDEN if f in d.columns]
    if a.facetas:
        hay = hay[:a.facetas]
    X = {k: d[v].to_numpy(float) for k, v in cj.items()}
    finito = np.ones(len(d), bool)
    for v in X.values():
        finito &= np.isfinite(v).all(1)

    print(f"pool {len(d)} parcelas, {len(hay)} respuestas, {a.draws} draws, "
          f"{a.n_boot} replicas, {a.jobs} jobs")
    print(f"  redes: {d.source.value_counts().to_dict()}")

    filas, t0 = [], time.time()
    for i, fac in enumerate(hay, 1):
        ok = finito & np.isfinite(d[fac]).to_numpy()
        y_todo = d[fac].to_numpy(float)
        idx = np.flatnonzero(ok)
        yi, bli = y_todo[idx], bloque[idx]

        # El OOF de los cuatro conjuntos sobre las MISMAS parcelas y los mismos folds: la
        # semilla va por (faceta, draw) y no por conjunto, asi que lo unico que cambia entre
        # columnas es el predictor.
        p = {}
        for nom in cj:
            p[nom] = np.full((a.draws, len(d)), np.nan)
            Xi = X[nom][idx]
            for draw in range(a.draws):
                p[nom][draw, idx] = M.oof(Xi, yi, bli, M.semilla(fac, draw), a.jobs, "bloques")

        # Mascara comun: una parcela entra solo si los cuatro conjuntos la predijeron en los
        # draws. Sin esto el oc2 de dos columnas de un mismo peldano no seria el mismo numero
        # y la resta dejaria de ser una diferencia de R2.
        usable = ok.copy()
        for nom in cj:
            usable &= np.isfinite(p[nom]).all(0)

        for esc, radio, cel, estratos in tramos(xy, a.radios, usable, es_pcl, celdas_de):
            etiqueta = esc if esc == "global" else f"{radio:g} km"
            for estrato, m in estratos.items():
                if m.sum() < M170.MIN_TEST:
                    continue
                inv = BQ.reindexar(cel[m])
                ym = y_todo[m]
                yc = BQ.centrar(ym, inv)
                oc2 = yc ** 2
                if oc2.sum() <= 0:
                    continue

                # LA PREDICCION SE CENTRA SOLO EN LA RAMA LOCAL. Centrarla tambien en la global
                # daria 1 - SSE(y - ybar, p - pbar) / SST, que es un R2 CORREGIDO POR SESGO: le
                # regala al modelo el error de nivel. El R2 global declarado --- y el que
                # reportan `scripts/170` y el manuscrito --- es 1 - SSE(y, p) / SST, sin tocar
                # la prediccion. Los dos coinciden solo si la media predicha iguala exactamente
                # la observada. La eleccion se hace una vez por tramo y no dentro del bucle de
                # draws, para que no pueda divergir de la verificacion de ocho lineas mas abajo.
                if esc == "global":
                    def e2_de(pk):
                        return (pk - ym) ** 2

                    def ref_de(pk):
                        return M.r2(ym, pk)
                else:
                    def e2_de(pk):
                        return (BQ.centrar(pk, inv) - yc) ** 2

                    def ref_de(pk):
                        return M170.r2_local(ym, pk, cel[m])[0]

                # Un solo groupby para los cuatro e2 y el oc2: el oc2 y la clave de bloque no
                # dependen del conjunto, y reducirlos cuatro veces daba cuatro veces el mismo
                # numero. Comprobado identico a reducir columna por columna.
                blm = bloque[m]
                # Promediar e2 entre draws y no los R2: el denominador no depende del draw, asi
                # que es el mismo numero y no una aproximacion.
                col = {f"e2_{nom}": np.mean([e2_de(p[nom][k][m]) for k in range(a.draws)],
                                            axis=0) for nom in cj}
                agr = (pd.DataFrame({"bloque": blm, **col, "oc2": oc2})
                       .groupby("bloque", as_index=False).sum())
                sb = {nom: agr[["bloque", f"e2_{nom}", "oc2"]].rename(
                    columns={f"e2_{nom}": "e2"}) for nom in cj}

                for nom in cj:
                    # Verificacion contra la implementacion de referencia, no contra una
                    # formula reescrita a mano: el R2 que sale de las sumas por bloque tiene
                    # que ser el de `155.r2` (global) o el de `170.r2_local` (local).
                    propio = 1 - sb[nom].e2.sum() / sb[nom].oc2.sum()
                    ref = np.mean([ref_de(p[nom][k][m]) for k in range(a.draws)])
                    assert abs(propio - ref) < 1e-9, (esc, estrato, nom, propio, ref)

                for nombre, con, sin in FP.PELDANOS:
                    r = BQ.bootstrap_pareado(
                        sb[sin], sb[con], a.n_boot,
                        BQ.semilla_prueba(fac, nombre, esc, radio, estrato))
                    filas.append(dict(faceta=fac, familia=FP.FAMILIA_DE.get(fac, "?"),
                                      peldano=nombre, con=con, sin=sin, escala=etiqueta,
                                      estrato=estrato, n=int(m.sum()),
                                      n_celdas=int(inv.max()) + 1, **r))
        print(f"  [{i}/{len(hay)}] {fac:24s} {time.time() - t0:6.0f} s")

    t = pd.DataFrame(filas)
    # BH por peldano Y estrato. La familia ancha incluye las cinco escalas porque la escala se
    # eligio despues de ver los datos; la angosta la fija. El estrato entra en la IDENTIDAD de
    # la familia y no queda fuera de la correccion: los estratos por red son un control de
    # confusion, pero el texto va a citar sus cifras y una cifra citada es una prueba. Lo que no
    # se hace es juntarlos con `todas` en una familia: son las mismas parcelas contadas dos
    # veces, y BH sobre pruebas anidadas no controla ninguna tasa interpretable.
    for col, claves in [("q_delta", ["peldano", "estrato"]),
                        ("q_delta_esc", ["peldano", "estrato", "escala"])]:
        t[col] = t.groupby(claves).p_delta.transform(
            lambda s: pd.Series(BQ.bh(s.to_numpy()), index=s.index))

    t["procedencia"] = (f"scripts/172_escalera_por_red.py, {a.draws} draws, bloques de "
                        f"{M.BLOQUE_M / 1000:g} km, celdas disjuntas, "
                        f"MIN_CELDA={M170.MIN_CELDA}, MIN_TEST={M170.MIN_TEST}, "
                        f"{a.n_boot} replicas de bootstrap por bloques, pureza {PUREZA}")
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.salida, index=False)
    print(f"\n-> {a.salida}\n")
    informe(t, a)


def informe(t: pd.DataFrame, a) -> None:
    """Las dos tablas que se leen en consola. Solo mira `t`, asi que se puede repetir
    sobre el CSV de una corrida vieja sin ajustar un solo bosque."""
    orden_esc = ["global"] + [f"{r:g} km" for r in a.radios]
    nom = "sensor sobre ubicacion+clima"
    sub = t[(t.peldano == nom) & (t.estrato == "todas")]
    print(f"{nom.upper()}, q sobre faceta x escala")
    piv = sub.pivot_table(index="faceta", columns="escala", values="delta")
    qs = sub.pivot_table(index="faceta", columns="escala", values="q_delta")
    for f in [x for x in FP.ORDEN if x in piv.index]:
        linea = f"  {f:24s}"
        for esc in orden_esc:
            if esc in piv.columns and np.isfinite(piv.loc[f, esc]):
                linea += f"{piv.loc[f, esc]:+7.3f}" + ("*" if qs.loc[f, esc] < 0.05 else " ")
            else:
                linea += "       -"
        print(linea)
    print(f"\n  facetas con q < 0,05: {int((sub.q_delta < 0.05).sum())} de {len(sub)}")

    print("\nPELDANOS POR RED (mediana entre facetas), para desconfundir escala de inventario")
    for nombre, _c, _s in FP.PELDANOS:
        piv = t[t.peldano == nombre].pivot_table(
            index="estrato", columns="escala", values="delta", aggfunc="median")
        print(f"\n  {nombre}")
        print(piv.reindex([e for e in ["todas", "parcelas_cl", "living_trees"]
                           if e in piv.index])[
            [c for c in orden_esc if c in piv.columns]].round(4).to_string())


if __name__ == "__main__":
    main()
