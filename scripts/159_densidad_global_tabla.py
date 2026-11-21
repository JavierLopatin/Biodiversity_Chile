#!/usr/bin/env python3
"""Estratificacion por densidad de muestreo en sPlotOpen, transcrita desde pop-os.

Por que este script existe y no calcula nada
--------------------------------------------
Las predicciones fuera de fold por parcela del repo global viven en
`results/rf_nulos_{km}km/pred_oof.parquet`, y `*.parquet` esta en su `.gitignore`, asi que
existen unicamente en pop-os. Alla se corrio `scripts/15_densidad_muestreo.py` (sin commitear
al 2026-10-16) y los resultados llegaron por mensaje entre sesiones, como texto.

La regla del repo es que ningun numero del manuscrito se escribe a mano en el `.tex`: cada
valor tiene que existir en un CSV bajo `results/tables/`. Este script es lo que hace cumplir
esa regla para unos valores que no se pueden recalcular de este lado. No los recalcula: los
declara, con su procedencia, para que la figura y el texto lean de un CSV y no de una
conversacion. El dia que `pred_oof.parquet` llegue a este disco, este script se reemplaza por
el calculo y los numeros tienen que coincidir.

Protocolo del que vienen, segun el mensaje de origen
----------------------------------------------------
- Vecino mas cercano sobre la esfera (cartesianas geocentricas, cKDTree da la cuerda, cuerda a
  arco), los mismos cortes que Chile con `right=False`, o sea [a, b).
- 1.079 parcelas comparten coordenada exacta con otra (vmc = 0) y caen en la clase densa.
- `r2_en_estrato` se calcula DENTRO de cada subconjunto de densidad, con el centrado habitual
  por bioma x banda de 10 grados de latitud.
- Modelo `amb+lsat`; nulo principal `ambiental` (clima + topografia); tambien `coords` y
  `coords_elev`.
- Folds aleatorios estratificados por bioma, 5 particiones, misma semilla y mismo RF.
- Los test usan las 9 facetas como pares. Wilcoxon exacto denso contra disperso: con 9 pares el
  minimo alcanzable es p = 0,0039, asi que ese valor es un piso y no una afirmacion de fuerza.

Salida
------
    results/tables/densidad_global.csv          una fila por (cantidad, conjunto, km, densidad)
    results/tables/densidad_global_facetas.csv  una fila por (faceta, densidad)
    results/tables/densidad_global_tests.csv    una fila por contraste

Uso:
    python scripts/159_densidad_global_tabla.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

SALIDA = Path(__file__).resolve().parents[1] / "results" / "tables"
FUENTE = ("pop-os scripts/15_densidad_muestreo.py, results/densidad_muestreo/, "
          "mensaje entre sesiones 2026-10-16")

DENSIDAD = ["<0.5", "0.5-1", "1-2", "2-5", ">5"]
N_PARCELAS = [6984, 1204, 1271, 1576, 2354]
VMC_MEDIANA_KM = 0.417

# Mediana entre las 9 facetas. (cantidad, conjunto, km) -> los cinco valores por densidad.
# `km = "random"` son folds aleatorios; el resto son bloques espaciales de ese tamano.
AGREGADO: dict[tuple[str, str, str], list[float]] = {
    # --- optimismo = R2 aleatorio - R2 en bloques, dentro de la misma clase de densidad
    ("optimismo", "amb+lsat",    "20"):   [0.201, 0.108, 0.062, 0.033, 0.005],
    ("optimismo", "ambiental",   "20"):   [0.226, 0.166, 0.076, 0.040, 0.010],
    ("optimismo", "coords",      "20"):   [0.326, 0.167, 0.135, 0.056, 0.016],
    ("optimismo", "coords_elev", "20"):   [0.255, 0.162, 0.100, 0.058, 0.011],
    ("optimismo", "landsat",     "20"):   [0.193, 0.057, 0.040, 0.023, 0.001],
    ("optimismo", "amb+lsat",    "100"):  [0.220, 0.142, 0.103, 0.079, 0.035],
    # --- margen de amb+lsat sobre el nulo ambiental, por tamano de bloque
    ("margen_ambiental", "amb+lsat", "20"):     [0.024, 0.033, 0.030, 0.027, 0.047],
    ("margen_ambiental", "amb+lsat", "50"):     [0.028, 0.041, 0.046, 0.048, 0.042],
    ("margen_ambiental", "amb+lsat", "100"):    [0.032, 0.034, 0.023, 0.036, 0.036],
    ("margen_ambiental", "amb+lsat", "200"):    [0.024, 0.048, 0.044, 0.037, 0.043],
    ("margen_ambiental", "amb+lsat", "500"):    [0.034, 0.038, 0.061, 0.037, 0.032],
    ("margen_ambiental", "amb+lsat", "1000"):   [0.017, 0.022, 0.043, 0.028, 0.044],
    ("margen_ambiental", "amb+lsat", "random"): [-0.002, -0.022, 0.029, 0.033, 0.036],
    # --- margen sobre el nulo de coordenadas
    ("margen_coords", "amb+lsat", "20"):     [0.119, 0.105, 0.112, 0.110, 0.105],
    ("margen_coords", "amb+lsat", "50"):     [0.114, 0.085, 0.137, 0.119, 0.100],
    ("margen_coords", "amb+lsat", "100"):    [0.124, 0.096, 0.135, 0.100, 0.092],
    ("margen_coords", "amb+lsat", "200"):    [0.128, 0.084, 0.096, 0.123, 0.123],
    ("margen_coords", "amb+lsat", "500"):    [0.118, 0.120, 0.108, 0.085, 0.104],
    ("margen_coords", "amb+lsat", "1000"):   [0.114, 0.090, 0.139, 0.127, 0.133],
    ("margen_coords", "amb+lsat", "random"): [0.029, 0.023, 0.092, 0.101, 0.099],
    # --- margen sobre coordenadas con elevacion
    ("margen_coords_elev", "amb+lsat", "20"):     [0.077, 0.077, 0.067, 0.073, 0.075],
    ("margen_coords_elev", "amb+lsat", "50"):     [0.061, 0.072, 0.085, 0.060, 0.065],
    ("margen_coords_elev", "amb+lsat", "100"):    [0.072, 0.068, 0.099, 0.063, 0.081],
    ("margen_coords_elev", "amb+lsat", "200"):    [0.068, 0.078, 0.075, 0.059, 0.053],
    ("margen_coords_elev", "amb+lsat", "500"):    [0.104, 0.069, 0.090, 0.061, 0.064],
    ("margen_coords_elev", "amb+lsat", "1000"):   [0.044, 0.064, 0.103, 0.074, 0.071],
    ("margen_coords_elev", "amb+lsat", "random"): [0.020, 0.009, 0.028, 0.043, 0.066],
    # --- R2 del modelo
    ("R2_modelo", "amb+lsat", "20"):     [0.191, 0.187, 0.209, 0.162, 0.114],
    ("R2_modelo", "amb+lsat", "100"):    [0.170, 0.144, 0.161, 0.121, 0.095],
    ("R2_modelo", "amb+lsat", "1000"):   [-0.001, 0.047, 0.086, 0.014, 0.022],
    ("R2_modelo", "amb+lsat", "random"): [0.404, 0.284, 0.266, 0.180, 0.123],
    # --- R2 de los nulos: el mecanismo de R5, el nulo gana mas que el modelo al pasar a aleatoria
    ("R2_nulo", "ambiental",   "20"):     [0.183, 0.110, 0.144, 0.103, 0.103],
    ("R2_nulo", "ambiental",   "random"): [0.406, 0.277, 0.209, 0.132, 0.121],
    ("R2_nulo", "coords",      "20"):     [0.027, 0.047, 0.056, 0.043, 0.072],
    ("R2_nulo", "coords",      "random"): [0.369, 0.248, 0.164, 0.098, 0.081],
}

# Por faceta. (cantidad, faceta) -> los cinco valores por densidad.
POR_FACETA: dict[tuple[str, str], list[float]] = {
    ("optimismo", "fd_dis"):          [0.183, 0.088, 0.054, 0.033, 0.005],
    ("optimismo", "fd_div"):          [0.119, 0.044, 0.022, 0.003, 0.003],
    ("optimismo", "fd_eve"):          [0.132, 0.108, 0.056, 0.049, 0.002],
    ("optimismo", "gdum_uniqueness"): [0.230, 0.138, 0.070, 0.049, 0.010],
    ("optimismo", "hill_q0"):         [0.256, 0.148, 0.109, 0.055, 0.016],
    ("optimismo", "hill_q1"):         [0.270, 0.127, 0.085, 0.067, 0.018],
    ("optimismo", "lcbd_ecoregion"):  [0.286, 0.224, 0.109, 0.029, 0.009],
    ("optimismo", "mntd_abund"):      [0.201, 0.107, 0.062, 0.019, 0.001],
    ("optimismo", "mpd_abund"):       [0.170, 0.085, 0.055, 0.032, 0.005],

    ("R2_modelo_20km", "fd_dis"):          [0.222, 0.196, 0.213, 0.146, 0.106],
    ("R2_modelo_20km", "fd_div"):          [0.057, 0.037, 0.054, 0.096, 0.069],
    ("R2_modelo_20km", "fd_eve"):          [0.056, 0.066, 0.106, 0.097, 0.095],
    ("R2_modelo_20km", "gdum_uniqueness"): [0.191, 0.187, 0.272, 0.183, 0.158],
    ("R2_modelo_20km", "hill_q0"):         [0.352, 0.347, 0.334, 0.354, 0.308],
    ("R2_modelo_20km", "hill_q1"):         [0.189, 0.261, 0.229, 0.233, 0.239],
    ("R2_modelo_20km", "lcbd_ecoregion"):  [0.075, -0.009, 0.157, 0.080, 0.114],
    ("R2_modelo_20km", "mntd_abund"):      [0.196, 0.092, 0.155, 0.162, 0.109],
    ("R2_modelo_20km", "mpd_abund"):       [0.277, 0.199, 0.209, 0.207, 0.213],

    ("R2_nulo_20km", "fd_dis"):          [0.187, 0.160, 0.152, 0.103, 0.045],
    ("R2_nulo_20km", "fd_div"):          [0.028, 0.012, 0.023, 0.073, 0.015],
    ("R2_nulo_20km", "fd_eve"):          [0.053, 0.043, 0.102, 0.070, 0.082],
    ("R2_nulo_20km", "gdum_uniqueness"): [0.150, 0.110, 0.212, 0.156, 0.111],
    ("R2_nulo_20km", "hill_q0"):         [0.350, 0.314, 0.307, 0.312, 0.305],
    ("R2_nulo_20km", "hill_q1"):         [0.202, 0.278, 0.199, 0.227, 0.224],
    ("R2_nulo_20km", "lcbd_ecoregion"):  [0.051, -0.023, 0.144, 0.079, 0.103],
    ("R2_nulo_20km", "mntd_abund"):      [0.183, 0.054, 0.129, 0.094, 0.051],
    ("R2_nulo_20km", "mpd_abund"):       [0.211, 0.149, 0.119, 0.154, 0.134],

    ("margen_ambiental_20km", "fd_dis"):          [0.035, 0.036, 0.061, 0.043, 0.061],
    ("margen_ambiental_20km", "fd_div"):          [0.029, 0.025, 0.031, 0.023, 0.054],
    ("margen_ambiental_20km", "fd_eve"):          [0.003, 0.023, 0.004, 0.027, 0.012],
    ("margen_ambiental_20km", "gdum_uniqueness"): [0.041, 0.076, 0.061, 0.027, 0.047],
    ("margen_ambiental_20km", "hill_q0"):         [0.002, 0.033, 0.027, 0.042, 0.003],
    ("margen_ambiental_20km", "hill_q1"):         [-0.013, -0.017, 0.030, 0.006, 0.015],
    ("margen_ambiental_20km", "lcbd_ecoregion"):  [0.024, 0.013, 0.013, 0.002, 0.010],
    ("margen_ambiental_20km", "mntd_abund"):      [0.014, 0.037, 0.026, 0.067, 0.058],
    ("margen_ambiental_20km", "mpd_abund"):       [0.066, 0.050, 0.090, 0.053, 0.079],
}

# Contrastes. `n_denso_mayor` cuenta en cuantas de las 9 facetas la clase densa supera a la
# dispersa. `p_wilcoxon` es sin corregir; `p_bonferroni6` corrige por los seis tamanos de bloque
# donde el contraste se repite, y es la cifra que decide.
TESTS = [
    dict(cantidad="optimismo", conjunto="amb+lsat", km="20", n_denso_mayor=9,
         p_wilcoxon=0.0039, p_bonferroni6=None, rho_mediana=-1.0, rho_curva=-1.0,
         p_rho_curva=0.001, lectura="monotono, 9/9, el piso con 9 pares"),
    dict(cantidad="optimismo", conjunto="amb+lsat", km="100", n_denso_mayor=9,
         p_wilcoxon=0.0039, p_bonferroni6=None, rho_mediana=-1.0, rho_curva=-1.0,
         p_rho_curva=0.001, lectura="igual contra bloques de 100 km"),
    dict(cantidad="margen_ambiental", conjunto="amb+lsat", km="20", n_denso_mayor=1,
         p_wilcoxon=0.039, p_bonferroni6=0.23, rho_mediana=0.3, rho_curva=0.6,
         p_rho_curva=0.29, lectura="disperso > denso en 8/9, no sobrevive correccion"),
    dict(cantidad="margen_ambiental", conjunto="amb+lsat", km="50", n_denso_mayor=2,
         p_wilcoxon=0.13, p_bonferroni6=0.78, rho_mediana=0.3, rho_curva=0.7,
         p_rho_curva=0.19, lectura="sin efecto"),
    dict(cantidad="margen_ambiental", conjunto="amb+lsat", km="100", n_denso_mayor=4,
         p_wilcoxon=0.20, p_bonferroni6=1.0, rho_mediana=0.2, rho_curva=0.7,
         p_rho_curva=0.19, lectura="sin efecto"),
    dict(cantidad="margen_ambiental", conjunto="amb+lsat", km="200", n_denso_mayor=3,
         p_wilcoxon=0.30, p_bonferroni6=1.0, rho_mediana=0.3, rho_curva=0.1,
         p_rho_curva=0.87, lectura="sin efecto"),
    dict(cantidad="margen_ambiental", conjunto="amb+lsat", km="500", n_denso_mayor=5,
         p_wilcoxon=0.43, p_bonferroni6=1.0, rho_mediana=-0.2, rho_curva=-0.3,
         p_rho_curva=0.62, lectura="sin efecto, signo invertido"),
    dict(cantidad="margen_ambiental", conjunto="amb+lsat", km="1000", n_denso_mayor=2,
         p_wilcoxon=0.16, p_bonferroni6=0.96, rho_mediana=0.2, rho_curva=0.9,
         p_rho_curva=0.037, lectura="rho de la curva alto con solo 5 puntos"),
    dict(cantidad="margen_ambiental", conjunto="amb+lsat", km="random", n_denso_mayor=1,
         p_wilcoxon=0.0078, p_bonferroni6=None, rho_mediana=0.8, rho_curva=0.9,
         p_rho_curva=0.037, lectura="bajo folds aleatorios el margen SI depende de densidad"),
    dict(cantidad="cambio_margen_random_menos_20km", conjunto="amb+lsat", km="random-20",
         n_denso_mayor=9, p_wilcoxon=0.0078, p_bonferroni6=None, rho_mediana=None,
         rho_curva=0.9, p_rho_curva=None,
         lectura="-0.034/-0.059/-0.022/-0.005/-0.002, el margen se borra en denso"),
]

# Razones de desvio estandar dentro de clase sobre el global, respuesta cruda. El piso de 0,30
# se predeclaro; ninguna celda cae por debajo, asi que con piso es igual que sin piso.
SD_RATIO = {
    "fd_dis":          [1.03, 1.00, 1.00, 0.89, 0.90],
    "fd_div":          [1.02, 0.96, 0.97, 0.98, 0.97],
    "fd_eve":          [0.98, 1.04, 1.03, 1.00, 1.02],
    "gdum_uniqueness": [0.94, 1.03, 0.98, 0.96, 1.13],
    "hill_q0":         [0.98, 1.11, 1.06, 0.98, 0.94],
    "hill_q1":         [0.92, 1.15, 1.14, 1.07, 0.92],
    "lcbd_ecoregion":  [1.01, 0.87, 1.08, 1.15, 0.85],
    "mntd_abund":      [1.05, 0.95, 1.02, 0.88, 0.91],
    "mpd_abund":       [1.02, 1.05, 1.07, 0.95, 0.85],
}


def main() -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)

    filas = []
    for (cantidad, conjunto, km), vals in AGREGADO.items():
        for d, n, v in zip(DENSIDAD, N_PARCELAS, vals):
            filas.append(dict(cantidad=cantidad, conjunto=conjunto, km=km, densidad=d,
                              n_parcelas=n, valor=v, procedencia=FUENTE))
    agr = pd.DataFrame(filas)
    agr.to_csv(SALIDA / "densidad_global.csv", index=False)

    filas = []
    for (cantidad, faceta), vals in POR_FACETA.items():
        for d, n, v in zip(DENSIDAD, N_PARCELAS, vals):
            filas.append(dict(cantidad=cantidad, faceta=faceta, densidad=d, n_parcelas=n,
                              valor=v, sd_ratio=SD_RATIO[faceta][DENSIDAD.index(d)],
                              procedencia=FUENTE))
    fac = pd.DataFrame(filas)
    fac.to_csv(SALIDA / "densidad_global_facetas.csv", index=False)

    tst = pd.DataFrame(TESTS).assign(procedencia=FUENTE)
    tst.to_csv(SALIDA / "densidad_global_tests.csv", index=False)

    print(f"vecino mas cercano mediano {VMC_MEDIANA_KM} km   "
          f"n por clase {dict(zip(DENSIDAD, N_PARCELAS))}   total {sum(N_PARCELAS):,}")
    print(f"piso de varianza 0.30: celdas por debajo = "
          f"{sum(1 for v in SD_RATIO.values() for x in v if x < 0.30)} de "
          f"{sum(len(v) for v in SD_RATIO.values())}")
    for nombre, d in [("densidad_global", agr), ("densidad_global_facetas", fac),
                      ("densidad_global_tests", tst)]:
        print(f"-> results/tables/{nombre}.csv   {len(d):,} filas")


if __name__ == "__main__":
    main()
