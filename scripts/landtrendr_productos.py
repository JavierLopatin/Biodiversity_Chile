"""Productos LandTrendr Chile enmascarados a bosque y vegetación nativa, listos para compartir.

Lee los trozos de LandTrendr (`data/landtrendr_chile/chunks`) y de MapBiomas Chile
(`data/mapbiomas_chile/chunks`, misma grilla) y escribe mosaicos nacionales de 30 m,
un archivo por capa:

    mascaras/   cobertura MapBiomas 2000 agrupada y máscara del dominio (vegetación en 2000)
    capas/      mayor perturbación abrupta dentro del dominio (yod, mag, dur, ...),
                n.º de eventos abruptos, y cobertura antes y después de la perturbación

Luego empaqueta todo con README.md (y los resúmenes del notebook 12, si existen) en
`data/landtrendr_chile/LandTrendr_Chile_vegetacion.zip`.

Uso:
    python scripts/landtrendr_productos.py              # todo
    python scripts/landtrendr_productos.py --limit 200  # prueba con 200 trozos, sin zip
"""

import argparse
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from joblib import Parallel, delayed
from rasterio.transform import from_origin
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
LT_DIR = ROOT / "data" / "landtrendr_chile"
MB_DIR = ROOT / "data" / "mapbiomas_chile" / "chunks"
OUT = LT_DIR / "productos"
ZIP = LT_DIR / "LandTrendr_Chile_vegetacion.zip"

CHUNK, SCALE, CRS, NODATA = 256, 30, "EPSG:32719", -32768
SIZE = CHUNK * SCALE
N_SEG, MIN_MAG, MAX_DUR = 6, 100, 4
BAND_NAMES = ["yod", "mag", "dur", "preval", "rate", "dsnr"] + [
    f"{r}_s{k}" for k in range(1, N_SEG + 1) for r in ["yod", "end", "mag", "dur", "preval"]
]
B = {n: i for i, n in enumerate(BAND_NAMES)}

# MapBiomas Chile Col. 1 agrupado (igual que notebooks/12_landtrendr_chile.py)
MB_YEARS = np.arange(2000, 2023)
COVER = ["sin dato", "bosque nativo", "plantación", "matorral", "pastizal/estepa", "humedal",
         "agrícola/pradera", "urbano", "sin vegetación/agua/hielo"]
COVER_CODES = {1: [1, 3, 4, 5, 6, 59, 60, 67], 2: [9], 3: [66], 4: [10, 12, 13, 63], 5: [11],
               6: [14, 15, 18, 19, 20, 21, 35, 36, 39, 40, 41], 7: [24],
               8: [22, 23, 25, 26, 27, 29, 30, 31, 32, 33, 34, 61]}
COVER_LUT = np.zeros(256, np.uint8)
for g, codes in COVER_CODES.items():
    COVER_LUT[codes] = g
VEG = [1, 2, 3, 4, 5]
U8_NODATA = 255
COVER_COLORS = ["#cccccc", "#1f6f3a", "#a0522d", "#9bbf4c", "#e3d18a", "#4fa3c7",
                "#f2b6c6", "#c0392b", "#888888"]

# nombre -> (carpeta, dtype, nodata, descripción)
LAYERS = {
    "cobertura_2000": ("mascaras", "uint8", U8_NODATA, "MapBiomas 2000 agrupado (0-8, ver README)"),
    "mascara_vegetacion_2000": ("mascaras", "uint8", U8_NODATA,
                                "1 = dominio (vegetación en 2000), 0 = excluido"),
    "yod": ("capas", "int16", NODATA, "año de la mayor perturbación abrupta"),
    "mag": ("capas", "int16", NODATA, "magnitud: caída de NBR x 1000"),
    "dur": ("capas", "int16", NODATA, "duración del segmento (años)"),
    "preval": ("capas", "int16", NODATA, "NBR x 1000 antes del cambio"),
    "rate": ("capas", "int16", NODATA, "mag / dur"),
    "dsnr": ("capas", "int16", NODATA, "mag / RMSE del ajuste x 100"),
    "n_eventos": ("capas", "uint8", U8_NODATA, "n.º de perturbaciones abruptas 2001-2026"),
    "cobertura_previa": ("capas", "uint8", U8_NODATA, "cobertura el año antes de yod (0-8)"),
    "cobertura_posterior": ("capas", "uint8", U8_NODATA,
                            "cobertura 2 años después de yod (0-8; solo yod <= 2020)"),
}


def parse_ij(p):
    i, j = re.match(r"LT_([+-]\d+)_([+-]\d+)", p.stem).groups()
    return int(i), int(j)


def chunk_layers(path):
    """Todas las capas de un trozo, como dict nombre -> array 256 x 256."""
    with rasterio.open(path) as src:
        a = src.read()
    with rasterio.open(MB_DIR / path.name.replace("LT_", "MB_")) as src:
        mb = COVER_LUT[src.read()]

    valid = a[B["yod_s1"]] != NODATA
    dom = valid & np.isin(mb[0], VEG)
    yod = a[B["yod"]]
    d = dom & (yod != NODATA)

    out = {
        "cobertura_2000": np.where(valid, mb[0], U8_NODATA).astype("uint8"),
        "mascara_vegetacion_2000": np.where(valid, dom, U8_NODATA).astype("uint8"),
    }
    for k in ["yod", "mag", "dur", "preval", "rate", "dsnr"]:
        out[k] = np.where(d, a[B[k]], NODATA).astype("int16")

    n_ev = np.zeros(yod.shape, np.uint8)
    for k in range(1, N_SEG + 1):
        sy, sm, sd = a[B[f"yod_s{k}"]], a[B[f"mag_s{k}"]], a[B[f"dur_s{k}"]]
        n_ev += (sy > 0) & (sm >= MIN_MAG) & (sd <= MAX_DUR)
    out["n_eventos"] = np.where(dom, n_ev, U8_NODATA).astype("uint8")

    rows, cols = np.indices(yod.shape)
    band = lambda y: np.clip(y, MB_YEARS[0], MB_YEARS[-1]) - MB_YEARS[0]
    before = mb[band(yod.astype(int) - 1), rows, cols]
    after = mb[band(yod.astype(int) + 2), rows, cols]
    out["cobertura_previa"] = np.where(d, before, U8_NODATA).astype("uint8")
    out["cobertura_posterior"] = np.where(d & (yod + 2 <= MB_YEARS[-1]), after,
                                          U8_NODATA).astype("uint8")
    return out


def batch(paths):
    return [(parse_ij(p), chunk_layers(p)) for p in paths]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="solo N trozos ya descargados (prueba, sin zip)")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()

    tifs = sorted((LT_DIR / "chunks").glob("*.tif"))
    ij = np.array([parse_ij(p) for p in tifs])
    i0, j1 = ij[:, 0].min(), ij[:, 1].max()
    W = (ij[:, 0].max() - i0 + 1) * CHUNK
    H = (j1 - ij[:, 1].min() + 1) * CHUNK
    if args.limit:  # los primeros N que ya tengan MapBiomas
        tifs = [p for p in tifs if (MB_DIR / p.name.replace("LT_", "MB_")).exists()][:args.limit]
    missing = [p for p in tifs if not (MB_DIR / p.name.replace("LT_", "MB_")).exists()]
    if missing:
        raise SystemExit(f"faltan {len(missing)} trozos MapBiomas, p. ej. {missing[0].name}")

    tr = from_origin(i0 * SIZE, (j1 + 1) * SIZE, SCALE, SCALE)
    dsts = {}
    for name, (folder, dtype, nodata, desc) in LAYERS.items():
        (OUT / folder).mkdir(parents=True, exist_ok=True)
        dst = rasterio.open(
            OUT / folder / f"{name}.tif", "w", driver="GTiff", width=W, height=H, count=1,
            dtype=dtype, nodata=nodata, crs=CRS, transform=tr, compress="deflate",
            predictor=2, tiled=True, blockxsize=CHUNK, blockysize=CHUNK, bigtiff="YES",
            sparse_ok=True,
        )
        dst.set_band_description(1, name)
        dst.update_tags(1, descripcion=desc)
        if name.startswith("cobertura"):  # paleta para que el SIG muestre las clases
            dst.write_colormap(1, {g: tuple(int(c[k:k + 2], 16) for k in (1, 3, 5)) + (255,)
                                   for g, c in enumerate(COVER_COLORS)})
        dsts[name] = dst

    batches = [tifs[k:k + 50] for k in range(0, len(tifs), 50)]
    done = 0
    for res in Parallel(n_jobs=args.jobs, return_as="generator")(delayed(batch)(b) for b in batches):
        for (i, j), layers in res:
            win = Window((i - i0) * CHUNK, (j1 - j) * CHUNK, CHUNK, CHUNK)
            for name, arr in layers.items():
                dsts[name].write(arr, 1, window=win)
        done += len(res)
        if done % 1000 < 50 or done == len(tifs):
            print(f"{done}/{len(tifs)} trozos", flush=True)
    for dst in dsts.values():
        dst.close()

    # pirámides para que QGIS abra los mosaicos nacionales sin leer todo
    for name, (folder, *_ ) in LAYERS.items():
        subprocess.run(["gdaladdo", "-q", "-r", "nearest", "--config", "COMPRESS_OVERVIEW",
                        "DEFLATE", str(OUT / folder / f"{name}.tif"), "4", "16", "64"], check=True)
    print("capas en", OUT)
    if args.limit:
        return

    # resúmenes del notebook 12 (con máscara), si ya corrió
    ana = LT_DIR / "analisis"
    for sub, pats in [("resumen", ["*_960m.tif", "*.csv"]), ("resumen/figs", ["figs/*.png"])]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
        for pat in pats:
            for f in ana.glob(pat):
                shutil.copy2(f, OUT / sub / f.name)
    shutil.copy2(LT_DIR / "regiones_gaul2025.gpkg", OUT / "regiones_gaul2025.gpkg")
    shutil.copy2(Path(__file__).with_name("landtrendr_productos_README.md"), OUT / "README.md")

    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                # los GeoTIFF ya van comprimidos: guardarlos sin recomprimir
                comp = zipfile.ZIP_STORED if f.suffix == ".tif" else zipfile.ZIP_DEFLATED
                z.write(f, Path(ZIP.stem) / f.relative_to(OUT), compress_type=comp)
    print(f"{ZIP} ({ZIP.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
