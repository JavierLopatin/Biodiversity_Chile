#!/usr/bin/env python3
"""El desfase ETM+ -> OLI de la reflectancia chilena, medido con el mismo protocolo del global.

POR QUE EXISTE. Los dos datasets llegan por cadenas distintas --- Chile por Data Cube Chile
(`src/biodiv/cube.py`) y el global por Earth Engine (`Biodiversity_Global/src/bioglobal/
landsat_ee.py`) --- y solo uno de los dos armoniza las bandas entre sensores. El global lo
hace con una regresion RMA por banda sobre Coleccion 2, al estilo de Roy et al. (2016), y
Chile no lo hace en ninguna parte: `biodiv.harmonize` opera sobre INDICES residualizados
contra la curva de la propia parcela y nunca toca las bandas, que son las que alimentan el
geomediano del diseno `RFG4c`. Esa asimetria hay que declararla en Metodos, y declararla
exige MEDIRLA del lado chileno con el mismo estimador, no suponerla.

EL PROTOCOLO ES EL DE `Biodiversity_Global/scripts/03b_coef_c2_etm_oli.py`:

  - Pares L7-L8 del MISMO pixel separados por <= 1 dia. En el traslape entre orbitas
    adyacentes hay pasadas con un dia de diferencia; con mas dias entra fenologia.
  - RMA (eje mayor reducido) y no OLS: los dos sensores tienen error de medida y OLS sesga
    la pendiente hacia cero por dilucion por regresion. Es la misma eleccion de Roy.
  - y = OLI, x = ETM+, banda por banda, sobre las parcelas reales del estudio.
  - Sin correccion topografica: en pares de un dia la geometria solar es casi la misma en
    las dos escenas, asi que lo que queda es desfase espectral.

Las tres filas por banda --- `chile_c2`, `global_c2`, `roy2016` --- se escriben juntas para
que la comparacion sea directa: si los coeficientes chilenos caen cerca de la identidad, no
armonizar Chile no es una omision sino una decision con una cota medida.

Salida: `results/tables/armonizacion_sensores.csv`.

Uso:
    python scripts/165_armonizacion_sensores.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
OBS = RAIZ / "data" / "derived" / "obs_center_unified.parquet"
GLOBAL = Path.home() / "Documents" / "GitHub" / "Biodiversity_Global"
COEF_GLOBAL = GLOBAL / "results" / "armonizacion" / "coef_c2_etm_oli.json"
SALIDA = RAIZ / "results" / "tables" / "armonizacion_sensores.csv"

BANDAS = ["blue", "green", "red", "nir", "swir1", "swir2"]
TOLERANCIA = pd.Timedelta("1D")

#: Roy et al. 2016, RSE 185:57-70, tabla 2: RMA ETM+ -> OLI en reflectancia de superficie,
#: ajustada sobre Coleccion 1.
ROY = {"pendiente": [0.9785, 0.9542, 0.9825, 1.0073, 1.0171, 0.9949],
       "intercepto": [-0.0095, -0.0016, -0.0022, -0.0021, -0.0030, 0.0029]}


def rma(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Eje mayor reducido. La pendiente es el cociente de desviaciones con el signo de r."""
    r = float(np.corrcoef(x, y)[0, 1])
    m = float(np.sign(r) * y.std() / x.std())
    return m, float(y.mean() - m * x.mean()), r


def pares(d: pd.DataFrame) -> pd.DataFrame:
    """L7 y L8 del mismo pixel a <= 1 dia, una fila por par."""
    cols = ["PlotObservationID", "time", *BANDAS]
    a = d[d.sensor == "landsat7"][cols].sort_values("time")
    b = d[d.sensor == "landsat8"][cols].sort_values("time")
    m = pd.merge_asof(a, b, on="time", by="PlotObservationID", tolerance=TOLERANCIA,
                      direction="nearest", suffixes=("_etm", "_oli"))
    return m.dropna(subset=[f"{b}_oli" for b in BANDAS])


def main() -> None:
    d = pd.read_parquet(OBS)
    p = pares(d)
    n_obs = d.groupby("PlotObservationID").size()

    filas = []
    for i, b in enumerate(BANDAS):
        x = p[f"{b}_etm"].to_numpy(float)
        y = p[f"{b}_oli"].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        m, k, r = rma(x[ok], y[ok])
        # La pendiente RMA solo esta identificada si la dispersion ENTRE parcelas domina al
        # ruido entre las dos lecturas del par; con r bajo, sd(y)/sd(x) mide cociente de
        # ruidos y no ganancia. Por eso se guarda tambien la diferencia pareada cruda, que
        # es libre de modelo y es la cota que el manuscrito necesita.
        dif = y[ok] - x[ok]
        filas.append(dict(fuente="chile_c2", banda=b, pendiente=round(m, 4),
                          intercepto=round(k, 4), r=round(r, 3), n=int(ok.sum()),
                          dif_mediana=round(float(np.median(dif)), 5),
                          dif_p25=round(float(np.percentile(dif, 25)), 5),
                          dif_p75=round(float(np.percentile(dif, 75)), 5),
                          sd_entre=round(float(x[ok].std()), 5)))

    cg = json.loads(COEF_GLOBAL.read_text())
    for i, b in enumerate(BANDAS):
        filas.append(dict(fuente="global_c2", banda=b, pendiente=cg["pendiente"][i],
                          intercepto=cg["intercepto"][i], r=cg["r"][i], n=cg["n"]))
        filas.append(dict(fuente="roy2016", banda=b, pendiente=ROY["pendiente"][i],
                          intercepto=ROY["intercepto"][i]))

    # NDVI, que es donde el desfase se vuelve visible a ojo: un cambio de banda chico pero
    # con signos opuestos en rojo y NIR se amplifica en el cociente.
    def ndvi(suf):
        nir, red = p[f"nir_{suf}"].to_numpy(float), p[f"red_{suf}"].to_numpy(float)
        return (nir - red) / (nir + red)
    dn = ndvi("oli") - ndvi("etm")
    dn = dn[np.isfinite(dn)]
    ndvi_dif = float(np.median(dn))
    ndvi_p25, ndvi_p75 = (float(np.percentile(dn, 25)), float(np.percentile(dn, 75)))

    t = pd.DataFrame(filas)
    t["ndvi_dif_mediana"] = round(ndvi_dif, 5)
    t["ndvi_dif_p25"] = round(ndvi_p25, 5)
    t["ndvi_dif_p75"] = round(ndvi_p75, 5)
    # La muestra del lado global, leida del mismo JSON que trae los coeficientes: sin ella
    # Metodos no puede citar sobre que se ajusto la transformacion que aplica.
    t["n_parcelas_global"] = int(cg["parcelas"])
    t["max_dias_global"] = int(cg["max_dias"])
    t["max_dias_chile"] = int(TOLERANCIA / pd.Timedelta("1D"))
    t["n_pares"] = len(p)
    t["n_parcelas_pares"] = p.PlotObservationID.nunique()
    t["n_parcelas"] = d.PlotObservationID.nunique()
    t["n_obs_total"] = len(d)
    t["n_obs_mediana_parcela"] = float(n_obs.median())
    t["frac_oli"] = round(float(d.sensor.isin(["landsat8", "landsat9"]).mean()), 3)
    t["procedencia"] = ("scripts/165_armonizacion_sensores.py; chile_c2 = RMA y=OLI x=ETM+ "
                        "sobre pares de <=1 dia en obs_center_unified.parquet; global_c2 = "
                        "Biodiversity_Global/scripts/03b; roy2016 = RSE 185:57-70 tabla 2")
    t.to_csv(SALIDA, index=False)

    print(f"pares L7-L8 <=1 dia : {len(p):,} en {p.PlotObservationID.nunique()} parcelas")
    print(f"observaciones       : {len(d):,} en {d.PlotObservationID.nunique()} parcelas, "
          f"mediana {n_obs.median():.0f} por parcela")
    print(f"fraccion OLI        : {d.sensor.isin(['landsat8', 'landsat9']).mean():.3f}")
    print()
    print(t[t.fuente != "roy2016"].pivot_table(index="banda", columns="fuente",
                                               values=["pendiente", "intercepto"])
          .reindex(BANDAS).round(4).to_string())
    print("\ndiferencia pareada OLI - ETM+ en reflectancia (mediana, p25-p75), y r del RMA:")
    print(t[t.fuente == "chile_c2"].set_index("banda")[
        ["dif_mediana", "dif_p25", "dif_p75", "r"]].to_string())
    print(f"\nNDVI: diferencia mediana pareada {ndvi_dif:+.4f}  "
          f"(p25 {ndvi_p25:+.4f}, p75 {ndvi_p75:+.4f})")
    print(f"\n-> {SALIDA}")


if __name__ == "__main__":
    main()
