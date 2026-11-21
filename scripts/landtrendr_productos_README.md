# LandTrendr Chile: perturbaciones de la vegetación 2001-2026, Coquimbo a Magallanes

Año e intensidad de la mayor perturbación abrupta de la vegetación por píxel de 30 m,
detectada con LandTrendr sobre series anuales Landsat y limitada a bosque y vegetación
nativa según MapBiomas Chile.

## Estructura

```
LandTrendr_Chile_vegetacion/
├── README.md
├── regiones_gaul2025.gpkg          regiones administrativas (FAO GAUL 2025), Coquimbo a Magallanes
├── mascaras/
│   ├── cobertura_2000.tif          MapBiomas 2000 agrupado en 9 clases (tabla abajo)
│   └── mascara_vegetacion_2000.tif 1 = dominio del análisis, 0 = excluido
├── capas/                          solo dentro del dominio; fuera = sin dato
│   ├── yod.tif                     año de la mayor perturbación abrupta
│   ├── mag.tif                     magnitud: caída de NBR x 1000
│   ├── dur.tif                     duración del segmento (años, 1-4)
│   ├── preval.tif                  NBR x 1000 antes del cambio
│   ├── rate.tif                    mag / dur
│   ├── dsnr.tif                    mag / RMSE del ajuste x 100
│   ├── n_eventos.tif               n.º de perturbaciones abruptas en la serie
│   ├── cobertura_previa.tif        cobertura MapBiomas el año antes de yod
│   └── cobertura_posterior.tif     cobertura MapBiomas 2 años después de yod
└── resumen/
    ├── *_960m.tif                  fracción perturbada, año mediano y magnitud media, bloques de 960 m
    ├── *.csv                       tablas por región, año y cobertura
    └── figs/*.png                  figuras del análisis
```

Todos los rasters de 30 m comparten grilla: EPSG:32719 (UTM 19S), 22 784 x 99 840 px,
GeoTIFF con compresión DEFLATE, en teselas de 256 px y con pirámides internas (abren
rápido en QGIS). Un píxel = 0.09 ha.

| capa | tipo | sin dato |
|---|---|---|
| `yod`, `mag`, `dur`, `preval`, `rate`, `dsnr` | Int16 | -32768 |
| `n_eventos`, `cobertura_*`, `mascara_vegetacion_2000` | UInt8 | 255 |

En las capas, "sin dato" significa una de tres cosas: fuera de las regiones, fuera del
dominio (máscara = 0) o sin perturbación abrupta detectada. `n_eventos` sí vale 0 dentro
del dominio cuando no hubo perturbaciones; usarla, o la máscara, para distinguir "sin
perturbación" de "fuera del dominio".

## Clases de cobertura

MapBiomas Chile, Colección 1 (2000-2022), agrupada:

| valor | clase | códigos MapBiomas | en el dominio |
|---|---|---|---|
| 0 | sin dato | — | no |
| 1 | bosque nativo | 3, 4, 5, 6, 59, 60, 67 | sí |
| 2 | plantación forestal | 9 | sí |
| 3 | matorral | 66 | sí |
| 4 | pastizal / estepa / otra formación natural no boscosa | 10, 12, 13, 63 | sí |
| 5 | humedal | 11 | sí |
| 6 | agrícola / pradera / mosaico de usos | 14, 15, 18-21, 35, 36, 39-41 | no |
| 7 | urbano / infraestructura | 24 | no |
| 8 | sin vegetación / agua / hielo / roca / salar | 22, 23, 25-27, 29-34, 61 | no |

El **dominio** son los píxeles de clase 1-5 en **2000**. Fijarlo al inicio de la serie
mantiene el denominador constante: un bosque convertido a cultivo en 2010 sigue contando
como perturbación (y aparece en `cobertura_posterior` como clase 6). Una plantación
establecida después de 2000 sobre terreno agrícola queda fuera.

`cobertura_previa` y `cobertura_posterior` usan la clasificación MapBiomas del año
indicado; para años posteriores a 2022 usan 2022. `cobertura_posterior` solo existe
para `yod <= 2020`.

## Método

* **Imágenes:** Landsat 5, 7, 8 y 9, Colección 2 Nivel 2 (reflectancia de superficie), 2000-2026.
  Se enmascaran nubes, sombras, nieve y saturación (QA_PIXEL, QA_RADSAT). OLI (L8/L9)
  se armoniza a ETM+ con los coeficientes de Roy et al. (2016). Landsat 7 solo hasta 2021.
* **Compuesto anual:** mediana de verano austral (diciembre del año anterior a marzo).
* **Índice:** NBR = (NIR - SWIR2) / (NIR + SWIR2), invertido (x -1000) para que la pérdida
  de vegetación sea positiva.
* **Segmentación:** `ee.Algorithms.TemporalSegmentation.LandTrendr` en Google Earth Engine,
  con maxSegments 6, spikeThreshold 0.9, vertexCountOvershoot 3, preventOneYearRecovery,
  recoveryThreshold 0.25, pvalThreshold 0.05, bestModelProportion 0.75 y
  minObservationsNeeded 6.
* **Mayor perturbación:** el segmento de pérdida de mayor magnitud entre los abruptos
  (duración <= 4 años), con magnitud >= 100 (0.10 de NBR) y mancha mínima de 11 píxeles
  conectados (~1 ha).
* **Eventos (`n_eventos`):** segmentos con magnitud >= 100 y duración <= 4, de cualquier
  orden en la serie.

Código: `scripts/gee_landtrendr_chile.py`, `scripts/gee_landtrendr_download.py`,
`scripts/gee_mapbiomas_download.py`, `scripts/landtrendr_productos.py` y
`notebooks/12_landtrendr_chile.ipynb` del repositorio Biodiversity_Chile.

## Advertencias

* **Borde inicial de la serie.** 2001-2002 concentran más perturbaciones que los años
  siguientes, sobre todo en Aysén y Magallanes occidentales, donde los compuestos
  Landsat tempranos tienen pocas escenas despejadas. Interpretar con cuidado los cambios
  en la Patagonia occidental antes de ~2004.
* **Estepa de Magallanes oriental.** Muestra un año mediano uniforme (~2008-2012) con
  magnitudes bajas; puede ser real (pastoreo, sequía) o ruido sobre vegetación rala.
* **Solo cambios abruptos.** Las declinaciones lentas (> 4 años) no aparecen en estas capas.
* **Máscara de un solo año.** La cobertura 2000 de MapBiomas tiene su propio error de
  clasificación, que se hereda en el dominio.

## Citar

* LandTrendr: Kennedy, R. E., Yang, Z. y Cohen, W. B. (2010). Detecting trends in forest
  disturbance and recovery using yearly Landsat time series: 1. LandTrendr — Temporal
  segmentation algorithms. *Remote Sensing of Environment*, 114, 2897-2910.
* LandTrendr en GEE: Kennedy, R. E. et al. (2018). Implementation of the LandTrendr
  algorithm on Google Earth Engine. *Remote Sensing*, 10, 691.
* Armonización OLI-ETM+: Roy, D. P. et al. (2016). Characterization of Landsat-7 to
  Landsat-8 reflective wavelength and normalized difference vegetation index continuity.
  *Remote Sensing of Environment*, 185, 57-70.
* MapBiomas Chile: Proyecto MapBiomas Chile, Colección 1 de mapas anuales de cobertura y
  uso del suelo de Chile, consultado en https://chile.mapbiomas.org.
* Regiones: FAO GAUL 2025 (Global Administrative Unit Layers).
