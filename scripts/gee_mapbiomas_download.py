"""MapBiomas Chile (Colección 1, 2000-2022) en la misma grilla que los trozos de LandTrendr.

Por cada trozo `data/landtrendr_chile/chunks/LT_<i>_<j>.tif` descarga por computePixels
el trozo homólogo de 256 x 256 px a 30 m en EPSG:32719, con las 23 clasificaciones
anuales (vecino más cercano, Uint8, 0 = sin dato). Así cada píxel LandTrendr tiene su
cobertura año a año y el notebook 12 puede limitar el análisis a bosque y vegetación nativa.

Reanudable: los trozos ya escritos se saltan.

Uso:
    python scripts/gee_mapbiomas_download.py --project ee-javierlopatin --limit 4
    python scripts/gee_mapbiomas_download.py --project ee-javierlopatin --workers 6
"""

import argparse
import io
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import rasterio

import gee_landtrendr_chile as lt
from gee_landtrendr_download import CHUNK, HV_URL, OUT_DIR as LT_DIR

ASSET = ("projects/mapbiomas-public/assets/chile/collection1/"
         "mapbiomas_chile_collection1_integration_v1")
YEARS = range(2000, 2023)
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "mapbiomas_chile"


def fetch(img, i, j, retries=6):
    name = f"MB_{i:+05d}_{j:+05d}"
    tif = OUT_DIR / "chunks" / f"{name}.tif"
    if tif.exists():
        return "existe"
    size = CHUNK * lt.SCALE
    request = {
        "expression": img,
        "fileFormat": "GEO_TIFF",
        "grid": {
            "dimensions": {"width": CHUNK, "height": CHUNK},
            "affineTransform": {
                "scaleX": lt.SCALE, "shearX": 0, "translateX": i * size,
                "shearY": 0, "scaleY": -lt.SCALE, "translateY": (j + 1) * size,
            },
            "crsCode": lt.CRS,
        },
    }
    for attempt in range(retries):
        try:
            raw = ee.data.computePixels(request)
            break
        except Exception as e:  # 429 / cuota / red: esperar y reintentar
            if attempt == retries - 1:
                raise RuntimeError(f"{name}: {e}") from e
            time.sleep(2 ** attempt * 5 + random.random() * 5)

    with rasterio.MemoryFile(io.BytesIO(raw)) as mem, mem.open() as src:
        data = src.read()
        profile = src.profile | {
            "driver": "GTiff", "compress": "deflate", "tiled": True,
            "blockxsize": CHUNK, "blockysize": CHUNK, "nodata": 0,
        }
        tmp = tif.with_suffix(".part")
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.write(data)
            for b, y in enumerate(YEARS, 1):
                dst.set_band_description(b, f"classification_{y}")
        tmp.rename(tif)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, help="solo los primeros N trozos (prueba)")
    args = ap.parse_args()

    ee.Initialize(project=args.project, opt_url=HV_URL)
    ee.data.setDeadline(300_000)

    chunks = [tuple(int(v) for v in re.match(r"LT_([+-]\d+)_([+-]\d+)", p.stem).groups())
              for p in sorted((LT_DIR / "chunks").glob("*.tif"))]
    if args.limit:
        mid = len(chunks) // 2
        chunks = chunks[mid: mid + args.limit]
    print(f"{len(chunks)} trozos")

    (OUT_DIR / "chunks").mkdir(parents=True, exist_ok=True)
    img = ee.Image(ASSET).select([f"classification_{y}" for y in YEARS]).unmask(0).toUint8()

    t0, counts, errors = time.time(), {"ok": 0, "existe": 0}, []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, img, i, j): (i, j) for i, j in chunks}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                counts[fut.result()] += 1
            except Exception as e:
                errors.append(str(e)[:300])
            if n % 200 == 0 or n == len(chunks):
                rate = n / (time.time() - t0)
                eta = (len(chunks) - n) / rate / 60 if rate else float("nan")
                print(f"{n}/{len(chunks)} {counts} errores={len(errors)} "
                      f"{rate * 60:.1f} trozos/min, faltan {eta:.0f} min", flush=True)

    for e in errors[:10]:
        print("ERROR", e)
    (OUT_DIR / "errores.txt").write_text("\n".join(errors))
    print(f"Listo en {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
