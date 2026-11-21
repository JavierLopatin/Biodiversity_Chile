"""Muestra estratificada de puntos con y sin cambio en bosque nativo y matorral.

Estratos: región (12) x cobertura MapBiomas 2000 (bosque nativo, matorral) x estado
(cambio, sin cambio) = 48. Asignación igual por estrato (~N / 48); si un estrato no
alcanza, el sobrante se reparte entre los demás. Dentro de cada estrato, muestreo
aleatorio simple sin reemplazo (se queda con los k píxeles de menor clave aleatoria).

* cambio: el píxel tiene mayor perturbación abrupta (`yod`).
* sin cambio: ninguna perturbación abrupta en toda la serie (`n_eventos == 0`).
* Solo píxeles cuya ventana de 3 x 3 comparte cobertura y estado, para que el punto sea
  interpretable en imagen y no caiga en un borde.

Cada punto lleva su peso (píxeles elegibles del estrato / puntos del estrato) para
estimar superficies sin sesgo. Lee las capas de `scripts/landtrendr_productos.py`.

Uso:
    python scripts/landtrendr_muestreo.py            # 5000 puntos
    python scripts/landtrendr_muestreo.py --n 2000 --seed 7
"""

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from joblib import Parallel, delayed
from rasterio.features import rasterize
from rasterio.windows import Window
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
PROD = ROOT / "data" / "landtrendr_chile" / "productos"
OUT = ROOT / "data" / "landtrendr_chile" / "muestreo"

CHUNK, NODATA, U8_NODATA = 256, -32768, 255
COVERS = {1: "bosque nativo", 3: "matorral"}      # valores de cobertura_2000
STATUS = {1: "cambio", 0: "sin cambio"}
KEEP = 2000                                       # candidatos por estrato y bloque
ATTRS = ["yod", "mag", "dur", "preval", "rate", "dsnr", "n_eventos",
         "cobertura_previa", "cobertura_posterior"]


def homogeneous(a):
    """True donde los 8 vecinos valen lo mismo que el centro (bordes del bloque: False)."""
    ok = np.zeros(a.shape, bool)
    c = a[1:-1, 1:-1]
    h = np.ones(c.shape, bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            h &= a[1 + di:a.shape[0] - 1 + di, 1 + dj:a.shape[1] - 1 + dj] == c
    ok[1:-1, 1:-1] = h
    return ok


def block_candidates(wins, geoms, transform, seed):
    rng = np.random.default_rng(seed)
    counts, cands = {}, []
    with rasterio.open(PROD / "mascaras" / "cobertura_2000.tif") as fc, \
         rasterio.open(PROD / "capas" / "yod.tif") as fy, \
         rasterio.open(PROD / "capas" / "n_eventos.tif") as fn:
        for w in wins:
            cov = fc.read(1, window=w)
            if not np.isin(cov, list(COVERS)).any():
                continue
            yod, nev = fy.read(1, window=w), fn.read(1, window=w)
            status = np.where(yod != NODATA, 1, np.where(nev == 0, 0, U8_NODATA))
            # clave de estrato por píxel: cobertura y estado homogéneos en 3 x 3
            key = np.where(np.isin(cov, list(COVERS)) & (status != U8_NODATA),
                           cov.astype(int) * 10 + status, -1)
            ok = homogeneous(key) & (key >= 0)
            if not ok.any():
                continue
            wt = rasterio.windows.transform(w, transform)
            bb = box(*rasterio.windows.bounds(w, transform))
            shapes = [(g, r) for g, r in geoms if g.intersects(bb)]
            if not shapes:
                continue
            rid = rasterize(shapes, out_shape=key.shape, transform=wt, fill=0, dtype="uint8")
            ok &= rid > 0
            rr, cc = np.nonzero(ok)
            k = key[rr, cc]
            reg = rid[rr, cc].astype(int)   # uint8 * 100 desborda
            u = rng.random(len(rr))
            for s in np.unique(reg * 100 + k):
                m = (reg * 100 + k) == s
                counts[s] = counts.get(s, 0) + int(m.sum())
                idx = np.nonzero(m)[0]
                if len(idx) > KEEP:
                    idx = idx[np.argpartition(u[idx], KEEP)[:KEEP]]
                cands.append(pd.DataFrame({
                    "estrato": s, "u": u[idx],
                    "fila": w.row_off + rr[idx], "col": w.col_off + cc[idx],
                }))
    return counts, cands


def allocate(counts, n):
    """Asignación igual con tope en lo disponible; el sobrante va a los estratos con margen."""
    alloc = {s: 0 for s in counts}
    left = n
    while left > 0:
        open_ = [s for s in counts if alloc[s] < counts[s]]
        if not open_:
            break
        q = max(left // len(open_), 1)
        for s in open_:
            add = min(q, counts[s] - alloc[s], left)
            alloc[s] += add
            left -= add
            if left == 0:
                break
    return alloc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    regions = gpd.read_file(PROD / "regiones_gaul2025.gpkg").to_crs("EPSG:32719")
    regions["norte"] = regions.geometry.centroid.y
    regions = regions.sort_values("norte", ascending=False).reset_index(drop=True)
    regions["rid"] = np.arange(1, len(regions) + 1)
    geoms = list(zip(regions.geometry, regions.rid))

    with rasterio.open(PROD / "capas" / "yod.tif") as src:
        transform, crs = src.transform, src.crs
        wins = [w for _, w in src.block_windows(1)]
    batches = [wins[k:k + 400] for k in range(0, len(wins), 400)]
    res = Parallel(n_jobs=-1, verbose=2)(
        delayed(block_candidates)(b, geoms, transform, args.seed + k)
        for k, b in enumerate(batches))

    counts = {}
    for c, _ in res:
        for s, v in c.items():
            counts[s] = counts.get(s, 0) + v
    cands = pd.concat([d for _, ds in res for d in ds], ignore_index=True)
    alloc = allocate(counts, args.n)

    cands = cands.sort_values("u")
    pts = cands[cands.groupby("estrato").cumcount() < cands.estrato.map(alloc)].copy()
    pts["rid"] = pts.estrato // 100
    pts["cob"] = pts.estrato % 100 // 10
    pts["est"] = pts.estrato % 10
    pts["region"] = pts.rid.map(dict(zip(regions.rid, regions.region)))
    pts["nombre_region"] = pts.rid.map(dict(zip(regions.rid, regions.nombre)))
    pts["cobertura_2000"] = pts.cob.map(COVERS)
    pts["estado"] = pts.est.map(STATUS)
    pts["pix_estrato"] = pts.estrato.map(counts)
    pts["n_estrato"] = pts.estrato.map(alloc)
    pts["peso_ha"] = pts.pix_estrato / pts.n_estrato * 0.09     # superficie que representa

    # centro del píxel y atributos LandTrendr / MapBiomas
    xs, ys = rasterio.transform.xy(transform, pts.fila.values, pts.col.values)
    pts["x_utm19s"], pts["y_utm19s"] = np.asarray(xs), np.asarray(ys)
    coords = list(zip(pts.x_utm19s, pts.y_utm19s))
    for a in ATTRS:
        folder = "capas"
        with rasterio.open(PROD / folder / f"{a}.tif") as src:
            v = np.array([x[0] for x in src.sample(coords)])
            pts[a] = np.where(v == src.nodata, np.nan, v)
    pts["borde_serie"] = pts.yod.isin([2001, 2002])

    gdf = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.x_utm19s, pts.y_utm19s),
                           crs=crs)
    ll = gdf.to_crs("EPSG:4326")
    gdf["lon"], gdf["lat"] = ll.geometry.x.round(6), ll.geometry.y.round(6)
    gdf = gdf.sort_values(["rid", "cob", "est", "u"]).reset_index(drop=True)
    gdf.insert(0, "id", np.arange(1, len(gdf) + 1))
    cols = ["id", "region", "nombre_region", "cobertura_2000", "estado", "lon", "lat",
            "x_utm19s", "y_utm19s", *ATTRS, "borde_serie", "pix_estrato", "n_estrato",
            "peso_ha", "geometry"]
    gdf = gdf[cols]
    gdf.to_crs("EPSG:4326").to_file(OUT / "puntos_muestreo.gpkg", driver="GPKG")
    gdf.drop(columns="geometry").to_csv(OUT / "puntos_muestreo.csv", index=False)

    tab = (gdf.groupby(["region", "cobertura_2000", "estado"], sort=False)
           .agg(puntos=("id", "size"), pixeles_elegibles=("pix_estrato", "first"))
           .reset_index())
    tab.to_csv(OUT / "resumen_estratos.csv", index=False)
    print(tab.pivot_table(index="region", columns=["cobertura_2000", "estado"],
                          values="puntos", sort=False).fillna(0).astype(int).to_string())
    print(f"{len(gdf)} puntos en {OUT}")


if __name__ == "__main__":
    main()
