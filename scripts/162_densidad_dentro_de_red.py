#!/usr/bin/env python3
"""¿El gradiente de densidad es la identidad del inventario con otro nombre?

TRES COSAS ESTAN CONFUNDIDAS ENTRE SI y hay que separarlas: la densidad local del muestreo,
el inventario de origen, y la zona de vegetacion. Parcelas-CL va de -37,9 a -30,3 grados
(mediana -33,4, Chile central mediterraneo) y Living Trees de -55,0 a -30,6 (mediana -40,1,
templado y subantartico), asi que quien dice "denso" podria estar diciendo "matorral del
centro". Lo que SI separa latitud de densidad, ya medido: en la franja de solape --- de -37,9 a
-30,6, donde conviven 1.052 parcelas de Parcelas-CL y 477 de Living Trees --- Parcelas-CL tiene
820 parcelas en la clase mas densa y Living Trees tiene 8. A la misma latitud. La densidad no
es latitud reetiquetada.

Queda el tipo de vegetacion, y para eso estan las zonas. Austral (al sur de -42) es Living
Trees puro, 671 parcelas y cero de Parcelas-CL, y cubre el rango de densidad de punta a punta
(39 parcelas a menos de 1 km, 498 a mas de 2). Sur (-42 a -36) es 1.104 Living Trees contra 105
Parcelas-CL. En esas dos zonas se puede preguntar por la densidad con el inventario y la
formacion vegetal practicamente fijos.

EL PROBLEMA. `scripts/155` agrupa las predicciones fuera de fold por densidad local y obtiene
un optimismo monotono de 0,172 a 0,004. Su docstring argumenta que los estratos del medio
mezclan las dos redes, pero no mide cuanto. Medido: la clase densa es 99,0 % Parcelas-CL ---
824 de 832 parcelas, con ocho de Living Trees en total --- y la V de Cramer entre estrato e
inventario es 0,829. O sea el EXTREMO de la curva coincide con el contraste de inventarios, y
una lectura escéptica diria que "densidad" es el inventario reetiquetado.

Lo que decide la cuestion no es el extremo sino si el gradiente SIGUE existiendo donde el
inventario ya no varia. Los cuatro estratos menos densos son 65 a 93 % Living Trees, asi que
hay sitio para preguntarlo.

DOS PREGUNTAS, DOS CORRIDAS.

(b) MISMO MODELO, DISTINTAS PARCELAS DE TEST. Se ajusta sobre el POOL UNIFICADO, exactamente
    como `155` --- que es como corre todo el resto del paper, y la razon por la que el area de
    parcela entra como covariable: Parcelas-CL es un compendio con doce tamanos distintos
    (78,5 a 10.000 m2, CV 2,79) y Living Trees es estandar con dos (250 y 500 m2, CV 0,26).
    Las predicciones fuera de fold se agrupan despues por inventario, por zona, y por las dos
    cosas a la vez. El modelo es identico entre celdas; lo unico que cambia es que parcelas se
    evaluan. Responde: con el inventario fijo, o con la zona fija, ¿el optimismo sigue cayendo
    con la densidad?

(a) MODELO AJUSTADO SOLO DENTRO DE LA RED. Se repite el ejercicio usando unicamente las
    parcelas de Living Trees, para entrenar y para evaluar. Es mas estricto: en (b) una parcela
    de test de Living Trees todavia puede tener vecinas de Parcelas-CL en el entrenamiento, y
    aqui no puede. Si el gradiente sobrevive a (a), no es identidad de inventario.

Parcelas-CL se reporta por simetria, con la advertencia de que fuera de su clase densa quedan
entre 40 y 86 parcelas por estrato y los R2 ahi son ruido.

Salida: `results/tables/densidad_dentro_de_red.csv` y `..._composicion.csv`.

Uso:
    python scripts/162_densidad_dentro_de_red.py [--draws 3] [--jobs 0]
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from biodiv import facetas_paper as FP          # noqa: E402

SALIDA = RAIZ / "results" / "tables"
MIN_TEST = 60          # por debajo, el R2 de la celda es ruido y no se reporta

#: Zonas por formacion vegetal dominante. Los cortes son los clasicos de Chile y no se eligen
#: mirando el resultado: -36 separa el matorral y bosque esclerofilo mediterraneo del bosque
#: templado, y -42 separa el templado del subantartico.
ZONA_CORTES = [-90.0, -42.0, -36.0, 0.0]
ZONA_ETIQ = ["austral", "sur", "centro"]


def _importar_155():
    ruta = RAIZ / "scripts" / "155_optimismo_por_densidad.py"
    spec = importlib.util.spec_from_file_location("dens155", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _importar_155()


def estratificar(d: pd.DataFrame) -> pd.DataFrame:
    """Densidad y bloque, con la MISMA geometria que 155.

    El vecino mas cercano se calcula siempre sobre el pool completo, incluso cuando despues se
    evalua una red sola: la densidad local de una parcela es una propiedad de donde esta, no
    del subconjunto que uno decida analizar. Recalcularla dentro de Living Trees convertiria a
    sus parcelas en artificialmente dispersas y borraria justamente lo que se quiere medir.
    """
    xy = d[["X_m", "Y_m"]].to_numpy(float)
    d = d.copy()
    d["vmc_km"] = cKDTree(xy).query(xy, k=2)[0][:, 1] / 1000.0
    d["estrato"] = pd.cut(d.vmc_km, bins=M.CORTES, labels=M.ETIQ, right=False)
    d["bloque"] = (np.floor(xy[:, 0] / M.BLOQUE_M).astype(int).astype(str) + "_" +
                   np.floor(xy[:, 1] / M.BLOQUE_M).astype(int).astype(str))
    d["zona"] = pd.cut(d.lat, bins=ZONA_CORTES, labels=ZONA_ETIQ)
    return d


def corrida(d, pred, hay, draws, jobs, *, rotulo, ajustar_en=None):
    """Optimismo por celda, con varios agrupamientos desde UN solo ajuste.

    `ajustar_en` restringe entrenamiento y test a ese inventario. Sin el, el modelo es el del
    pool unificado y lo unico que cambia entre celdas es que parcelas de test se cuentan.

    Los agrupamientos se calculan todos en la misma pasada porque comparten las predicciones:
    refitear para cada corte seria pagar tres veces lo mismo y, peor, introducir diferencias de
    semilla entre cortes que despues se leerian como efecto.
    """
    sub = d if ajustar_en is None else d[d.source == ajustar_en].reset_index(drop=True)
    X, Xn = sub[pred].to_numpy(float), sub[M.NULO].to_numpy(float)
    ok = np.isfinite(X).all(1) & np.isfinite(Xn).all(1)
    filas = []
    for faceta in hay:
        y = sub[faceta].to_numpy(float)
        m = ok & np.isfinite(y)
        if m.sum() < 200:
            continue
        Xm, Xnm, ym, bm = X[m], Xn[m], y[m], sub.bloque.to_numpy()[m]
        src = sub.source.to_numpy()[m]
        est = sub.estrato.to_numpy()[m]
        zon = sub.zona.to_numpy()[m]
        for draw in range(draws):
            p_ = {}
            for proto in ("aleatorio", "bloques"):
                r = M.semilla(f"{rotulo}|{faceta}|{proto}", draw)
                p_[proto] = (M.oof(Xm, ym, bm, r, jobs, proto),
                             M.oof(Xnm, ym, bm, M.semilla(f"{rotulo}|{faceta}|{proto}", draw),
                                   jobs, proto))
            # (corte, etiqueta de la celda, mascara) para los cuatro agrupamientos
            cortes = [("pool", "todas", np.ones(len(ym), bool))]
            cortes += [("red", r, src == r) for r in np.unique(src)]
            cortes += [("zona", z, zon == z) for z in ZONA_ETIQ if (zon == z).any()]
            cortes += [("zona_x_red", f"{z}|{r}", (zon == z) & (src == r))
                       for z in ZONA_ETIQ for r in np.unique(src)]
            for corte, celda, base in cortes:
                for e in M.ETIQ:
                    c = base & (est == e)
                    n = int(c.sum())
                    if n < MIN_TEST:
                        continue
                    rr = {proto: (M.r2(ym[c], p_[proto][0][c]),
                                  M.r2(ym[c], p_[proto][1][c])) for proto in p_}
                    filas.append(dict(
                        corrida=rotulo, corte=corte, celda=celda, estrato=e,
                        faceta=faceta, draw=draw, n_test=n,
                        R2_diseno_aleatorio=rr["aleatorio"][0],
                        R2_diseno_bloques=rr["bloques"][0],
                        R2_nulo_aleatorio=rr["aleatorio"][1],
                        R2_nulo_bloques=rr["bloques"][1],
                        optimismo=rr["aleatorio"][0] - rr["bloques"][0],
                        margen_bloques=rr["bloques"][0] - rr["bloques"][1]))
        print(f"  {rotulo}  {faceta}", flush=True)
    return pd.DataFrame(filas)


def resumen(t: pd.DataFrame, rotulo: str, cortes=("pool", "red", "zona")) -> None:
    from scipy.stats import spearmanr, wilcoxon
    for corte in cortes:
        for celda, d in t[t.corte == corte].groupby("celda"):
            piv = (d.groupby(["faceta", "estrato"], observed=True)
                     .optimismo.median().unstack())
            piv = piv.reindex(columns=[c for c in M.ETIQ if c in piv.columns])
            if piv.shape[1] < 3:
                continue
            med = piv.median()
            n = d.groupby("estrato", observed=True).n_test.median().reindex(med.index)
            completo = piv.dropna(axis=0, how="any")
            cab = f"{rotulo} | {corte}={celda}"
            print(f"\n--- {cab}   ({len(completo)} facetas completas de {len(piv)})")
            print(pd.DataFrame({"optimismo": med.round(4),
                                "n_test": n.round(0)}).T.to_string())
            if len(completo) >= 4:
                idx = np.arange(completo.shape[1])
                rho = float(np.median([spearmanr(idx, f).statistic
                                       for f in completo.to_numpy()]))
                a, b = completo.iloc[:, 0], completo.iloc[:, -1]
                try:
                    pv = wilcoxon(a, b).pvalue
                except ValueError:
                    pv = float("nan")
                print(f"    rho mediano {rho:+.2f} | denso>disperso {int((a > b).sum())}/"
                      f"{len(completo)} | Wilcoxon p={pv:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=0)
    a = ap.parse_args()
    if a.jobs == 0:
        a.jobs = max(1, (os.cpu_count() or 2) - 1)

    d, pred = M.datos()
    d = estratificar(d)
    hay = [f for f in FP.ORDEN if f in d.columns]
    print(f"pool {len(d):,} parcelas, {len(pred)} predictores, {len(hay)} variables, "
          f"{a.draws} draws, {a.jobs} jobs")

    comp = pd.crosstab(d.estrato, d.source)
    comp.to_csv(SALIDA / "densidad_dentro_de_red_composicion.csv")
    print("\n=== composicion de cada estrato ===")
    print(comp.assign(total=comp.sum(axis=1),
                      pct_parcelas_cl=(100 * comp.parcelas_cl / comp.sum(axis=1)).round(1))
              .to_string())

    t_b = corrida(d, pred, hay, a.draws, a.jobs, rotulo="pool_eval_por_red")
    t_a = corrida(d, pred, hay, a.draws, a.jobs, rotulo="solo_living_trees",
                  ajustar_en="living_trees")
    t = pd.concat([t_b, t_a], ignore_index=True)
    t.to_csv(SALIDA / "densidad_dentro_de_red.csv", index=False)

    resumen(t_b, "(b) modelo del POOL UNIFICADO", cortes=("pool", "red", "zona"))
    print("\n" + "=" * 78)
    print("ZONA x INVENTARIO: austral y sur son casi Living Trees puro, asi que ahi el")
    print("gradiente de densidad se mide con inventario Y formacion vegetal fijos.")
    resumen(t_b, "(b) pool, zona x red", cortes=("zona_x_red",))
    print("\n" + "=" * 78)
    resumen(t_a, "(a) modelo ajustado SOLO en Living Trees", cortes=("pool", "zona"))
    print(f"\n-> results/tables/densidad_dentro_de_red.csv   {len(t):,} filas")


if __name__ == "__main__":
    main()
