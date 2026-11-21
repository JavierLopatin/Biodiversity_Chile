#!/usr/bin/env python3
"""Que fija cuanto infla la validacion aleatoria: la geometria del muestreo, no la extension.

El paper reporta que los folds aleatorios suben el R2 en 171 de 171 comparaciones, por una
mediana de +0,158 (`optimism_gap.csv`). Pero la corrida de las cuatro extensiones
(`scripts/136`, `escalas_completo_*.csv`) mide +0,022 a extension NACIONAL, sobre la misma
rejilla de 20 km. Un factor de siete entre dos numeros que el texto llama los dos
"nacionales".

Las dos medidas no son del mismo pool: `optimism_gap` sale de la fase de tamizaje, que es
Parcelas-CL sola (1.082 parcelas, -37,9 a -30,2 grados), y la corrida de escalas es Living
Trees sola (2.020 parcelas, 24,3 grados). Este script muestra que lo que separa a las dos no
es la extension --- la de Parcelas-CL es TRES VECES MAS CHICA y su optimismo es SEIS VECES
MAYOR, o sea al revés de lo que predice un argumento de extension --- sino a que distancia
deja cada protocolo el dato de entrenamiento mas cercano a cada parcela evaluada.

Eso es lo unico que un protocolo de validacion controla, y es el diagnostico de Mila et al.
2022: un R2 fuera de fold mide interpolacion en la medida en que esa distancia caiga dentro
del rango de autocorrelacion residual. El rango residual tras descontar ubicacion esta medido
en `autocorrelacion_rango.csv` y va de 2 a 25 km, con mediana cerca de 10 km.

Tres productos:

1. **Geometria de cada red.** Vecino etiquetado mas cercano, bloques de 20 km ocupados y
   parcelas por bloque, por inventario.
2. **Lo que hace cada protocolo.** Distancia de cada parcela de test a su parcela de
   entrenamiento mas cercana, bajo folds aleatorios y bajo bloques de 20 km. Los bloques dan
   casi la misma geometria en las dos redes; el aleatorio no.
3. **La descomposicion del gap de `optimism_gap`.** `kfold5_window` es un split aleatorio
   SALVO que mantiene juntas las parcelas cuyas ventanas de extraccion de 5x5 pixeles se
   solapan. La resta aisla la pseudorreplica de pixel del optimismo espacial real.

Salida: `results/tables/geometria_muestreo.csv`, `results/tables/optimismo_descompuesto.csv`.

Uso:
    python scripts/153_geometria_muestreo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
TAB = ROOT / "results" / "tables"
sys.path.insert(0, str(ROOT / "src"))

BLOQUE_M = 20_000.0
SEMILLA = 42
#: los dos inventarios del pool unificado, mas el pool entero
REDES = {"parcelas_cl": "Parcelas-CL (pool de tamizaje, optimism_gap)",
         "living_trees": "Living Trees (corrida de escalas)",
         "ambos": "pool unificado"}

#: sPlotOpen, para medir la geometria de la replica global con la misma vara. NADA de esto se
#: versiona: son datos ajenos (CC-BY, Sabatini et al. 2021, doi:10.1111/geb.13346, y Zanne et
#: al. 2014, Dryad doi:10.5061/dryad.63q27, CC0). Se baja asi, una vez:
#:
#:   curl -sL -o splotopen.zip "https://idata.idiv.de/ddm/Data/DownloadZip/3474?version=5806"
#:   unzip -o splotopen.zip "sPlotOpen_header*.txt" "sPlotOpen_DT*.txt"
#:   curl -sL -o GlobalWoodinessDatabase.csv \
#:     "https://raw.githubusercontent.com/ejedwards/reanalysis_zanne2014/master/dryad/GlobalWoodinessDatabase.csv"
#:
#: Dryad bloquea la descarga automatica (403); el espejo de Edwards tiene el tamano identico al
#: que lista la API de Dryad (1.372.836 bytes). Si falta la cabecera, el script sigue sin el
#: peldano global y lo dice; si falta DT o la lenosidad, mide la cabecera entera y lo dice.
#: Las entradas viven en el repo y no en un scratchpad de sesion. Estuvieron en uno, con los
#: nombres que deja el navegador --- `sPlotOpen_header(3).txt` ---, y eso hacia el peldano
#: global irreproducible en cualquier otra maquina y borrable entre sesiones: el directorio es
#: temporal. Los nombres de aqui son los que deja el `unzip` documentado arriba.
DIR_SPLOT = Path(__file__).resolve().parents[1] / "data" / "external" / "splotopen"
RUTA_SPLOT = DIR_SPLOT / "sPlotOpen_header.txt"
RUTA_DT = DIR_SPLOT / "sPlotOpen_DT.txt"
RUTA_LENOSA = DIR_SPLOT / "GlobalWoodinessDatabase.csv"
R_TIERRA = 6371.0088

#: Los cuatro umbrales son los de Biodiversity_Global/scripts/01_ingest_splotopen.py y
#: scripts/02_fraccion_lenosa.py, que es donde se definio el pool de 13.389 parcelas de la
#: replica. Aqui se reaplican sobre la descarga publica para poder medir la geometria de ESAS
#: parcelas y no de sPlotOpen entero, que es un conjunto distinto (95.104).
ANIO_MIN, INCERT_MAX_M = 2000, 300.0
AREA_MIN_M2, AREA_MAX_M2 = 100.0, 10000.0
FRAC_LENOSA_MIN, COB_RESUELTA_MIN = 0.25, 0.8


def clave_bloque(xy: np.ndarray) -> pd.Series:
    return pd.Series(np.floor(xy[:, 0] / BLOQUE_M).astype(int).astype(str) + "_"
                     + np.floor(xy[:, 1] / BLOQUE_M).astype(int).astype(str))


def vecino_mas_cercano(xy: np.ndarray) -> np.ndarray:
    """Distancia en km de cada parcela a OTRA parcela, no a si misma (de ahi el k=2)."""
    return cKDTree(xy).query(xy, k=2)[0][:, 1] / 1000.0


def dist_a_entrenamiento(xy: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Distancia en km de cada parcela de test a su parcela de ENTRENAMIENTO mas cercana.

    Es la cantidad que un protocolo de validacion fija, y la unica. Se acumula sobre los
    cinco folds, asi que cada parcela aparece exactamente una vez.
    """
    out = []
    for f in np.unique(fold):
        te, tr = xy[fold == f], xy[fold != f]
        if len(te) and len(tr):
            out.append(cKDTree(tr).query(te, k=1)[0] / 1000.0)
    return np.concatenate(out)


def folds(xy: np.ndarray, protocolo: str, rng: np.random.Generator) -> np.ndarray:
    if protocolo == "aleatorio":
        return rng.permutation(len(xy)) % 5
    cl = clave_bloque(xy)
    bl = cl.unique()
    return cl.map(dict(zip(bl, rng.permutation(len(bl)) % 5))).to_numpy()


def geometria_esfera(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Vecino mas cercano en km sobre la esfera, no sobre un plano proyectado.

    A escala global proyectar a un plano deja de ser inocuo, asi que las posiciones van a
    coordenadas cartesianas sobre la esfera y la distancia de cuerda se convierte a arco. Por
    debajo de 100 km las dos difieren en menos de una parte en 10^5, pero la conversion es
    gratis y la afirmacion queda defendible a cualquier distancia.
    """
    la, lo = np.radians(np.asarray(lat)), np.radians(np.asarray(lon))
    xyz = np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * R_TIERRA
    cuerda = cKDTree(xyz).query(xyz, k=2)[0][:, 1]
    return 2 * R_TIERRA * np.arcsin(np.clip(cuerda / (2 * R_TIERRA), 0, 1))


def fila_splot(rotulo: str, red: str, d: pd.DataFrame) -> dict:
    vmc = geometria_esfera(d.lat.to_numpy(), d.lon.to_numpy())
    return dict(red=red, rotulo=rotulo, n=len(d),
                bloques_20km=float("nan"), parcelas_por_bloque=float("nan"),
                grados_latitud=float(d.lat.max() - d.lat.min()),
                vmc_mediana_km=float(np.median(vmc)),
                vmc_p25_km=float(np.percentile(vmc, 25)),
                vmc_p75_km=float(np.percentile(vmc, 75)),
                frac_vmc_bajo_1km=float((vmc < 1).mean()),
                frac_vmc_bajo_05km=float((vmc < 0.5).mean()))


def frac_lenosa(ids: set) -> pd.DataFrame | None:
    """Fraccion lenosa de la cobertura por parcela, desde la lenosidad de cada especie.

    Reproduce Biodiversity_Global/scripts/02. La lenosidad por especie sale de la Global
    Woodiness Database; una especie no listada se resuelve por su genero SOLO si todas las
    especies del genero en la base comparten clase, porque inventar la clase de un genero
    mixto seria peor que dejarla desconocida. La clase 'variable' y lo no resuelto quedan
    fuera del denominador, y por eso la fraccion viene con su propia confianza
    (`cob_resuelta`): sin exigirle un minimo, una parcela con el 5 % de su cobertura
    resuelta reportaria una fraccion tan firme como una con el 100 %.

    El indice de especies se arma con la tabla COMPLETA, 'variable' incluida, y la clase se
    anula despues de intentar el genero. El orden importa: una especie listada como
    'variable' esta resuelta --- la base dice que su lenosidad no es constante, que es un
    dato, no un vacio --- y no debe caer al genero. Filtrar W/H antes del cruce la deja
    indistinguible de una especie ausente y la hace heredar la clase del genero, que es
    precisamente lo que la base niega. Sobre las 21.101 parcelas de area eso resolvia 31
    parcelas de mas en el umbral de 0,8 y 26 de mas al final.
    """
    if not (RUTA_DT.exists() and RUTA_LENOSA.exists()):
        return None
    w = pd.read_csv(RUTA_LENOSA)
    esp = w.set_index("gs").woodiness
    wh = w[w.woodiness.isin(["W", "H"])]
    gen = (wh.assign(gen=wh.gs.str.split().str[0]).groupby("gen").woodiness
             .agg(lambda x: x.iloc[0] if x.nunique() == 1 else None).dropna())
    trozos = []
    for ch in pd.read_csv(RUTA_DT, sep="\t", low_memory=False, encoding="latin-1",
                          chunksize=2_000_000,
                          usecols=["PlotObservationID", "Species", "Relative_cover"]):
        trozos.append(ch[ch.PlotObservationID.isin(ids)])
    dt = pd.concat(trozos, ignore_index=True)
    binomio = dt.Species.astype(str).str.split().str[:2].str.join(" ")
    clase = binomio.map(esp).fillna(binomio.str.split().str[0].map(gen))
    clase = clase.where(clase.isin(["W", "H"]))
    cob = pd.to_numeric(dt.Relative_cover, errors="coerce").fillna(0.0)
    g = pd.DataFrame({"id": dt.PlotObservationID, "cob": cob, "clase": clase})
    agg = pd.DataFrame({
        "cob_tot": g.groupby("id").cob.sum(),
        "cob_res": g.cob.where(g.clase.notna(), 0.0).groupby(g.id).sum(),
        "cob_len": g.cob.where(g.clase.eq("W"), 0.0).groupby(g.id).sum()})
    agg["cob_resuelta"] = agg.cob_res / agg.cob_tot.replace(0, np.nan)
    agg["frac_lenosa_cob"] = agg.cob_len / agg.cob_res.replace(0, np.nan)
    return agg.reset_index()


def splotopen() -> list[dict]:
    """La geometria de sPlotOpen: la descarga entera y el pool de la replica, por separado.

    Lo que esta medicion contesta es una prediccion hecha ANTES de verla: si el optimismo lo
    fija la distancia entre parcelas y no la extension, entonces la replica global --- que
    infla $+0{,}166$, ocho veces lo de Living Trees --- tiene que estar agrupada a corta
    distancia pese a cubrir 125 grados de latitud. Lo esta, y lo esta en las dos lecturas: la
    descarga entera deja el 54 % de las parcelas con una vecina a menos de 500 m, y el pool
    filtrado de la replica el 52 %. La distincion importa porque son conjuntos distintos
    --- 95.104 contra 13.389 --- y medir el primero para hablar del segundo seria otra
    afirmacion; que las dos coincidan es lo que deja el argumento sin esa grieta.

    Los cuatro filtros se reaplican aqui en vez de leer el parquet de la replica porque ese
    vive en otra maquina. Reproducen 13.389 de las 13.389 que publica
    Biodiversity_Global/docs/08 --- 26 parcelas, 0,19 % --- diferencia que no se persigue:
    cambia la geometria en menos de lo que cambia entre versiones del dataset.
    """
    if not RUTA_SPLOT.exists():
        print(f"  (sin {RUTA_SPLOT.name}: se omite el peldano global; ver DIR_SPLOT)")
        return []
    h = pd.read_csv(RUTA_SPLOT, sep="\t", low_memory=False).rename(columns={
        "PlotObservationID": "id", "Latitude": "lat", "Longitude": "lon",
        "Location_uncertainty": "incert_m", "Releve_area": "area_m2",
        "Date_of_recording": "fecha"})
    d = h.dropna(subset=["lat", "lon"])
    filas = [fila_splot("sPlotOpen, descarga entera", "splotopen", d)]

    # Cada filtro va en dos pasos, campo conocido y luego umbral, porque en pandas
    # `NaN >= x` es False: juntarlos contaria una parcela sin area como "area fuera de
    # rango", que es otra afirmacion. Releve_area falta en el 29,5 % de sPlotOpen.
    casc = [("descarga con coordenada", len(d))]
    anio = pd.to_datetime(d.fecha, errors="coerce").dt.year
    anio = anio.fillna(pd.to_numeric(d.fecha, errors="coerce"))
    d, anio = d[anio.notna()], anio[anio.notna()]
    casc.append(("fecha conocida", len(d)))
    d = d[anio >= ANIO_MIN]
    casc.append((f"ano >= {ANIO_MIN}", len(d)))
    inc = pd.to_numeric(d.incert_m, errors="coerce")
    d, inc = d[inc.notna()], inc[inc.notna()]
    casc.append(("incertidumbre conocida", len(d)))
    d = d[inc <= INCERT_MAX_M]
    casc.append((f"incertidumbre <= {INCERT_MAX_M:g} m", len(d)))
    ar = pd.to_numeric(d.area_m2, errors="coerce")
    d, ar = d[ar.notna()], ar[ar.notna()]
    casc.append(("area conocida", len(d)))
    d = d[(ar >= AREA_MIN_M2) & (ar <= AREA_MAX_M2)]
    casc.append((f"area {AREA_MIN_M2:g}-{AREA_MAX_M2:g} m2", len(d)))

    lenosa = frac_lenosa(set(d.id))
    if lenosa is None:
        print(f"  (sin {RUTA_DT.name} o {RUTA_LENOSA.name}: el peldano global queda sin el "
              "filtro de lenosidad, y por tanto no es el pool de la replica)")
    else:
        d = d.merge(lenosa, on="id", how="left")
        d = d[(d.cob_resuelta >= COB_RESUELTA_MIN) & d.frac_lenosa_cob.notna()]
        casc.append((f"lenosidad resuelta >= {COB_RESUELTA_MIN:g}", len(d)))
        d = d[d.frac_lenosa_cob >= FRAC_LENOSA_MIN]
        casc.append((f"frac lenosa >= {FRAC_LENOSA_MIN:g}", len(d)))

    print("\n--- cascada de filtros de la replica global ---")
    n0 = prev = casc[0][1]
    for nombre, n in casc:
        print(f"  {nombre:30s} {n:7,d}  ({100 * n / n0:5.1f} % del total, "
              f"{100 * n / max(prev, 1):5.1f} % del paso anterior)")
        prev = n
    rotulo = ("sPlotOpen, pool de la replica" if lenosa is not None
              else "sPlotOpen, filtros 1-3 (sin lenosidad)")
    filas.append(fila_splot(rotulo, "splotopen_replica", d))
    return filas


def geometria() -> pd.DataFrame:
    pu = pd.read_parquet(DERIVED / "plots_unified.parquet")
    filas = []
    for red, rotulo in REDES.items():
        d = pu if red == "ambos" else pu[pu.source == red]
        xy = d[["X_m", "Y_m"]].to_numpy(float)
        vmc = vecino_mas_cercano(xy)
        nb = clave_bloque(xy).nunique()
        fila = dict(red=red, rotulo=rotulo, n=len(xy), bloques_20km=nb,
                    parcelas_por_bloque=len(xy) / nb,
                    grados_latitud=float(d.lat.max() - d.lat.min()),
                    vmc_mediana_km=float(np.median(vmc)),
                    vmc_p25_km=float(np.percentile(vmc, 25)),
                    vmc_p75_km=float(np.percentile(vmc, 75)),
                    frac_vmc_bajo_1km=float((vmc < 1).mean()))
        # Una semilla fija por red: lo que se compara entre protocolos es la geometria que
        # cada uno impone, no el sorteo.
        for protocolo in ("aleatorio", "bloques"):
            rng = np.random.default_rng(SEMILLA)
            dte = dist_a_entrenamiento(xy, folds(xy, protocolo, rng))
            fila[f"dist_train_{protocolo}_mediana_km"] = float(np.median(dte))
            fila[f"dist_train_{protocolo}_p90_km"] = float(np.percentile(dte, 90))
        fila["razon_bloques_sobre_aleatorio"] = (fila["dist_train_bloques_mediana_km"]
                                                 / fila["dist_train_aleatorio_mediana_km"])
        fila["frac_vmc_bajo_05km"] = float((vmc < 0.5).mean())
        filas.append(fila)
    filas.extend(splotopen())
    return pd.DataFrame(filas)


def descompone_gap() -> pd.DataFrame:
    """Separa la pseudorreplica de pixel del optimismo espacial, dentro de `optimism_gap`.

    `kfold5_window` agrupa por componente conexa del grafo "estas dos parcelas comparten
    pixeles de la ventana de extraccion de 5x5". Medido en `biodiv.cv.window_components`, el
    split aleatorio parte 126 de 135 componentes y deja 557 parcelas (51,5 %) con pixeles en
    los dos lados. Fuera de esos componentes el esquema es tan libre como el aleatorio --- los
    componentes miden 150 m --- asi que la resta aisla el leak de pixel.
    """
    d = (pd.read_csv(TAB / "optimism_gap.csv")
         .dropna(subset=["kfold5_random", "kfold5_block20", "kfold5_window"]))
    d["leak_pixel"] = d.kfold5_random - d.kfold5_window
    d["espacial_20km"] = d.kfold5_window - d.kfold5_block20
    d["total"] = d.kfold5_random - d.kfold5_block20
    return d


def main() -> None:
    g = geometria()
    g.to_csv(TAB / "geometria_muestreo.csv", index=False)
    print("GEOMETRIA DE CADA RED Y DE CADA PROTOCOLO\n")
    col = ["red", "n", "parcelas_por_bloque", "grados_latitud", "vmc_mediana_km",
           "frac_vmc_bajo_1km", "frac_vmc_bajo_05km", "dist_train_aleatorio_mediana_km",
           "dist_train_bloques_mediana_km", "razon_bloques_sobre_aleatorio"]
    print(g[col].round(3).to_string(index=False))
    print(f"\n-> {TAB}/geometria_muestreo.csv")

    d = descompone_gap()
    d.to_csv(TAB / "optimismo_descompuesto.csv", index=False)
    print("\n\nEL GAP DE optimism_gap, DESCOMPUESTO "
          f"({len(d)} comparaciones modelo x variable)\n")
    print(d[["leak_pixel", "espacial_20km", "total"]].median().round(3).to_string())
    print(f"\n  pseudorreplica de pixel como fraccion del gap (mediana de la razon): "
          f"{(d.leak_pixel / d.total).median():.3f}")
    print(f"  comparaciones con leak de pixel > 0: {(d.leak_pixel > 0).sum()} de {len(d)}")
    print(f"\n-> {TAB}/optimismo_descompuesto.csv")

    # El rango residual es la vara contra la que se leen las distancias de arriba: una
    # distancia muy por dentro del rango significa que el R2 mide interpolacion.
    r = pd.read_csv(TAB / "autocorrelacion_rango.csv")
    ru = r[r.version == "residual_ubicacion"].rango_emp_km.dropna()
    print(f"\n\nVARA DE COMPARACION: rango empirico tras descontar ubicacion, sobre "
          f"{len(ru)} variables")
    print(f"  p25 {ru.quantile(0.25):.1f} km   mediana {ru.median():.1f} km   "
          f"p75 {ru.quantile(0.75):.1f} km")


if __name__ == "__main__":
    main()
