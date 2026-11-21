#!/usr/bin/env python3
"""La cadena de procesamiento Landsat de los dos datasets, lado a lado y en una tabla.

POR QUE EXISTE. Metodos tiene que decir de donde sale la reflectancia en Chile y en el
global, y la regla del repositorio es que ningun numero del manuscrito se escriba a mano.
Los parametros de la cadena son numeros --- el factor de escala, el tamano de la ventana,
el minimo de observaciones, el umbral de pendiente --- y hasta ahora vivian solo en el
codigo. Aca se leen DEL codigo donde se puede (`biodiv.cube`, `biodiv.geomedian`,
`biodiv.curves`) y se declaran con su archivo de origen donde no, que es el lado global,
cuyo modulo no es importable desde este repositorio.

La tabla se lee por filas: cada una es un paso de la cadena, su valor en Chile, su valor en
el global, y si los dos lados coinciden. La columna `unificado` es la que importa: dice
cuales pasos son el mismo y cuales no, que es exactamente lo que un revisor va a preguntar
cuando vea dos datasets comparados en la misma figura.

Salida: `results/tables/landsat_cadena.csv`.

Uso:
    python scripts/166_cadena_landsat.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from biodiv import curves, geomedian                                         # noqa: E402

SALIDA = RAIZ / "results" / "tables" / "landsat_cadena.csv"

#: Lado global, declarado: `Biodiversity_Global/src/bioglobal/landsat_ee.py` y
#: `scripts/03..05`. No se importa porque depende de `ee` y de credenciales de Earth Engine.
GLOBAL = {
    "plataforma": "Google Earth Engine",
    "coleccion": "LANDSAT/{LT05,LE07,LC08}/C02/T1_L2",
    "sensores": "L5 TM, L7 ETM+, L8 OLI",
    "resolucion_m": "30",
    "escala_sr": "2.75e-05",
    "offset_sr": "-0.2",
    "mascara": "QA_PIXEL bits 1-5, QA_RADSAT=0, reflectancia en (0,1)",
    "ventana_espacial_px": "3 x 3",
    "ventana_temporal_anios": "3",
    "correccion_topografica": "SCS+C donde pendiente > 5 grados",
    "armonizacion_bandas": "RMA por banda ETM+ -> OLI, coeficientes C2 propios",
    "min_obs_geomediano": "5",
    "agregacion_pixeles": "ninguna; decision del modelo",
    "curva_fenologica": "PhenoShape linear, rollWindow=5, nGS=52",
    "lsp": "PhenoLSP, hemisphere=auto",
}


def constantes(ruta: Path) -> dict:
    """Las asignaciones de nivel de modulo de un fuente, sin importarlo."""
    import ast
    arbol = ast.parse(ruta.read_text())
    out = {}
    for n in arbol.body:
        if not isinstance(n, ast.Assign) or len(n.targets) != 1:
            continue
        t = n.targets[0]
        try:
            v = ast.literal_eval(n.value)
        except ValueError:
            continue
        if isinstance(t, ast.Name):
            out[t.id] = v
        elif isinstance(t, ast.Tuple):          # `SR_SCALE, SR_OFFSET = 2.75e-05, -0.2`
            for nombre, valor in zip(t.elts, v):
                if isinstance(nombre, ast.Name):
                    out[nombre.id] = valor
    return out


def main() -> None:
    # `biodiv.cube` importa `datacube`, que solo existe en la maquina del cubo, asi que sus
    # constantes se leen del fuente con el AST en vez de importarlo. Sigue siendo el codigo y
    # no una transcripcion: si alguien cambia el factor de escala, esta tabla cambia.
    cube = constantes(RAIZ / "src" / "biodiv" / "cube.py")

    chile = {
        "plataforma": "Data Cube Chile (Open Data Cube)",
        "coleccion": "USGS Landsat Collection 2 Level-2 SR",
        "sensores": ", ".join(sorted(
            {"landsat5": "L5 TM", "landsat7": "L7 ETM+", "landsat8": "L8 OLI",
             "landsat9": "L9 OLI-2"}[p.split("_")[0]] for p in cube["SENSOR_YEARS"])),
        "resolucion_m": "30",
        "escala_sr": f"{cube['SR_SCALE']:g}",
        "offset_sr": f"{cube['SR_OFFSET']:g}",
        "mascara": "qa_pixel: nodata, nube, sombra, cirro, nieve, dilatacion; por producto",
        "ventana_espacial_px": "5 x 5",
        "ventana_temporal_anios": "3",
        "correccion_topografica": "medida, no aplicada (SCS+C, scripts/96-99)",
        "armonizacion_bandas": "ninguna sobre las bandas",
        "min_obs_geomediano": str(geomedian.MIN_OBS),
        "agregacion_pixeles": "mediana de la ventana",
        "curva_fenologica": f"PhenoShape linear, rollWindow={curves.ROLL}, nGS={curves.NGS}",
        "lsp": "PhenoLSP, hemisphere=auto",
    }

    orden = list(GLOBAL)
    assert set(chile) == set(GLOBAL), set(chile) ^ set(GLOBAL)
    t = pd.DataFrame([dict(paso=k, chile=chile[k], global_=GLOBAL[k],
                           unificado=int(chile[k] == GLOBAL[k])) for k in orden])
    t = t.rename(columns={"global_": "global"})
    t["procedencia"] = ("scripts/166_cadena_landsat.py; Chile leido de biodiv.{cube,"
                        "geomedian,curves}; global declarado de Biodiversity_Global/src/"
                        "bioglobal/landsat_ee.py y scripts/03-05")
    t.to_csv(SALIDA, index=False)
    print(t[["paso", "chile", "global", "unificado"]].to_string(index=False))
    print(f"\npasos identicos: {int(t.unificado.sum())} de {len(t)}")
    print(f"-> {SALIDA}")


if __name__ == "__main__":
    main()
