#!/usr/bin/env python3
"""Capas de predictores de las tres teselas de ejemplo con el tratamiento de sPlotOpen.

Mismas teselas y anios que results/maps/rf_tiles_chile/make_tiles.py (10 km, 333 x 333
pixeles de 30 m), con el procesamiento de las parcelas (src/biodiv/scsc_standard.py):

- Grilla: la nativa de Landsat de la zona UTM del centro de la tesela, la misma de la que
  sale el pixel de cada parcela. Respecto de make_tiles.py la tesela queda centrada en el
  mismo punto y corrida menos de un pixel. Las escenas de la otra zona UTM se llevan a esa
  grilla con el vecino mas cercano.
- Reflectancia por pixel: escenas del anio de la tesela - 1 al anio + 1, mascara (QA_PIXEL
  bits 1 a 5, QA_RADSAT, bandas en (0, 1)), SCS+C con c por banda y escena estimado sobre
  los pixeles vegetados de la tesela (NDVI > 0.2 e IL > 0, un pixel de cada 3),
  normalizacion de L5 y L7 a OLI, promedio de las escenas del mismo dia y mediana
  geometrica con biodiv.geomedian (MIN_OBS observaciones claras; NaN si hay menos).
  En las parcelas c sale del circulo de 5,000 m; aca, de la tesela.
- Terreno: terrain() de scripts/03 con la regla de terreno llano (scripts/186), sobre el
  DEM Copernicus GLO-30 remuestreado a la grilla de la tesela.
- Clima: bio1 a bio19 de data/derived/cr2met_normal_1991_2020.nc, celda mas cercana.

Salida: results/maps/rf_tiles_chile_standard/<tesela>/<tesela>_<anio>_predictors.tif
(float32, una banda por predictor, descripcion = nombre de la columna), predictors.json y
paridad.csv; report.json en la carpeta.

Uso:
    python scripts/187_tiles_standard.py
    python scripts/187_tiles_standard.py z2_lat-35.9
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "results" / "maps" / "rf_tiles_chile_standard"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "biodiv"))
import scsc_standard as sc                    # noqa: E402
from biodiv import geomedian as gmod          # noqa: E402
from biodiv.bioclim import NAMES as BIO, bioclim   # noqa: E402


def _script(name: str):
    path = next((ROOT / "scripts").glob(f"{name}_*.py"))
    spec = importlib.util.spec_from_file_location(f"s{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


s186 = _script("186")

ID = sc.ID
LAEA = "+proj=laea +lat_0=-35 +lon_0=-71 +datum=WGS84 +units=m +no_defs"
RES, NPX, HALO, JOBS, THREADS = 30, 333, 20, 8, 24
#: esquina de la ventana de 40 km + desplazamiento (LAEA), anio objetivo; de make_tiles.py
TILES = {
    "z1_lat-33.4": ((40000 + 15000, 160000 + 10000), 2022),
    "z2_lat-35.9": ((-160000 + 27500, -120000 + 22500), 2021),
    "z3_lat-40.2": ((-240000 + 22500, -600000 + 20000), 2014),
}
TOPO = s186.VARS
GM = [f"gm_band_{b}" for b in sc.BANDS] + ["gm_ndvi", "gm_evi", "gm_kndvi", "gm_nbr",
                                           "gm_savi", "gm_emad", "gm_smad", "gm_bcmad"]
COLS = ["lon", "lat"] + TOPO + BIO + GM


def tile_grid(lx: float, ly: float):
    """Zona UTM, transformacion afin y coordenadas de centro de pixel de la tesela."""
    from affine import Affine
    from pyproj import Transformer
    lon0, lat0 = Transformer.from_crs(LAEA, "EPSG:4326", always_xy=True).transform(
        lx + 5000, ly + 5000)
    epsg = 32619 if lon0 >= -72.0 else 32618
    cx, cy = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform(
        lon0, lat0)
    # bordes de pixel en 15 + 30 k, como los archivos de Landsat
    xmin = np.floor((cx - NPX * RES / 2 - 15) / RES) * RES + 15
    ymax = np.floor((cy - NPX * RES / 2 - 15) / RES) * RES + 15 + NPX * RES
    tr = Affine(RES, 0.0, xmin, 0.0, -RES, ymax)
    x = xmin + (np.arange(NPX) + 0.5) * RES
    y = ymax - (np.arange(NPX) + 0.5) * RES
    return epsg, tr, x, y


def read_scene(task: dict):
    """Las seis bandas de una escena sobre la tesela, corregidas y normalizadas, con NaN
    donde el pixel no pasa la mascara. Devuelve None si ningun pixel esta despejado."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.session import AWSSession
    from rasterio.vrt import WarpedVRT
    tr, epsg = task["transform"], task["epsg"]

    def read(b):
        with rasterio.Env(AWSSession(requester_pays=True), **sc.GDAL_OPTS):
            with rasterio.open(task["paths"][b]) as src:
                if src.crs.to_epsg() == epsg:
                    t = src.transform
                    return sc._read_box(src, int(round((t.f - tr.f) / RES)),
                                        int(round((tr.c - t.c) / RES)), NPX, NPX), True
                with WarpedVRT(src, crs=f"EPSG:{epsg}", transform=tr, width=NPX, height=NPX,
                               resampling=Resampling.nearest, src_nodata=None,
                               nodata=0) as vrt:
                    return vrt.read(1), False

    try:
        qa, native = read("qa_pixel")
        clear = (qa != 0) & ((qa & 1) == 0) & ((qa & sc.QA_BITS) == 0)
        if not clear.any():
            return None
        names = sc.FILE_BANDS + ["qa_radsat"]
        with ThreadPoolExecutor(len(names)) as pool:
            data = dict(zip(names, [d for d, _ in pool.map(read, names)]))
    except rasterio.errors.RasterioIOError as e:
        if any(m in str(e) for m in ("404", "ObjectNotFound", "does not exist")):
            return task["scene"]
        raise
    r = np.stack([data[b] for b in sc.FILE_BANDS]).astype(float) * sc.SR_SCALE + sc.SR_OFFSET
    ok = clear & (data["qa_radsat"] == 0) & ((r > 0) & (r < 1)).all(axis=0)
    if not ok.any():
        return None
    slope, aspect = task["slope"], task["aspect"]
    s, a = np.radians(slope), np.radians(np.nan_to_num(aspect))
    z, phi = np.radians(90.0 - task["sun_elevation"]), np.radians(task["sun_azimuth"])
    il = np.cos(s) * np.cos(z) + np.sin(s) * np.sin(z) * np.cos(a - phi)
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (r[3] - r[2]) / (r[3] + r[2])
    g = slice(None, None, sc.STEP)
    fit = (ok & (ndvi > 0.2) & (il > 0))[g, g]
    x = il[g, g][fit]
    c = np.full(6, np.nan)
    if x.size >= 2 and x.std() > 0:
        for j in range(6):
            m, k = np.polyfit(x, r[j][g, g][fit], 1)
            if m > 0 and k / m > 0:
                c[j] = k / m
    steep = slope > sc.SLOPE_MIN
    shadow = steep & (il <= 0)
    v = r.copy()
    lit = steep & ~shadow
    for j in np.flatnonzero(np.isfinite(c)):
        v[j][lit] *= ((np.cos(s) * np.cos(z) + c[j]) / (il + c[j]))[lit]
    if task["sensor"] in sc.TM_ETM:
        v = sc.OLI_M[:, None, None] * v + sc.OLI_K[:, None, None]
    keep = ok & ~shadow
    v[:, ~keep] = np.nan
    return dict(day=task["time"].floor("D"), sensor=task["sensor"], v=v.astype("float32"),
                c_ok=np.isfinite(c), n_fit=int(x.size), native=native,
                n_shadow=int((ok & shadow).sum()), n_clear=int(keep.sum()))


def gm_rows(X: np.ndarray) -> np.ndarray:
    """X: (dias, nx, 6) de una fila de la tesela -> (nx, 15): conteo y las columnas GM."""
    out = np.full((X.shape[1], 15), np.nan)
    for ix in range(X.shape[1]):
        x = X[:, ix, :].astype(float)
        x = x[np.isfinite(x).all(axis=1)]
        out[ix, 0] = len(x)
        if len(x) >= gmod.MIN_OBS:
            gm = gmod.geometric_median(x)
            idx = gmod.indices_from_bands(dict(zip(gmod.BANDS, gm)))
            out[ix, 1:7] = gm
            out[ix, 7:12] = [idx[k] for k in ("ndvi", "evi", "kndvi", "nbr", "savi")]
            out[ix, 12:15] = gmod.mads(x, gm)
    return out


def tile_dem(dc, epsg: int, tr) -> np.ndarray:
    from affine import Affine
    from odc.geo.geobox import GeoBox
    from scipy import ndimage
    n = NPX + 2 * HALO
    gbox = GeoBox((n, n), Affine(RES, 0.0, tr.c - HALO * RES, 0.0, -RES, tr.f + HALO * RES),
                  f"EPSG:{epsg}")
    dem = dc.load(product="copernicus_dem_30", like=gbox, resampling="bilinear")
    if dem.sizes.get("time", 0):
        dem = dem.isel(time=0)
    elev = dem["elevation"].values.astype(float)
    elev = np.where(elev <= -1000, np.nan, elev)
    if np.isnan(elev).any() and not np.isnan(elev).all():
        elev = np.where(np.isnan(elev), ndimage.generic_filter(
            np.nan_to_num(elev), np.nanmean, size=3, mode="nearest"), elev)
    return elev


def one_tile(dc, tile: str, plots, normal) -> dict:
    import rasterio
    from odc.geo.geom import polygon
    from pyproj import Transformer
    (lx, ly), year = TILES[tile]
    epsg, tr, x, y = tile_grid(lx, ly)
    tt, t0 = {}, time.time()
    to_ll = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    xx, yy = np.meshgrid(x, y)
    lon, lat = to_ll.transform(xx, yy)

    # terreno, con la latitud de cada pixel
    elev = tile_dem(dc, epsg, tr)
    xh = tr.c + (np.arange(-HALO, NPX + HALO) + 0.5) * RES
    yh = tr.f - (np.arange(-HALO, NPX + HALO) + 0.5) * RES
    _, lat_h = to_ll.transform(*np.meshgrid(xh, yh))
    terr = {k: v[HALO:-HALO, HALO:-HALO] for k, v in s186.terrain_flat(elev, lat_h).items()}
    tt["terreno_s"] = round(time.time() - t0, 1)

    # escenas
    t0 = time.time()
    x0, x1, y0, y1 = tr.c, tr.c + NPX * RES, tr.f - NPX * RES, tr.f
    poly = polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], crs=f"EPSG:{epsg}")
    tasks = []
    for product in sc.PRODUCTS:
        for d in dc.find_datasets(product=product, geopolygon=poly,
                                  time=(f"{year - 1}-01-01", f"{year + 1}-12-31")):
            props = d.metadata_doc["properties"]
            tasks.append(dict(
                time=pd.Timestamp(d.center_time).tz_localize(None),
                sensor=product.split("_")[0], scene=d.metadata_doc.get("label", str(d.id)),
                paths={b: sc._path(d, b) for b in sc.FILE_BANDS + ["qa_pixel", "qa_radsat"]},
                sun_elevation=float(props["eo:sun_elevation"]),
                sun_azimuth=float(props["eo:sun_azimuth"]), transform=tr, epsg=epsg,
                slope=terr["slope"].astype(float), aspect=terr["aspect"].astype(float)))
    with ThreadPoolExecutor(THREADS) as ex:
        res = list(ex.map(read_scene, tasks))
    missing = [r for r in res if isinstance(r, str)]
    scenes = [r for r in res if isinstance(r, dict)]
    tt["landsat_s"] = round(time.time() - t0, 1)

    # promedio por dia y mediana geometrica
    t0 = time.time()
    days = sorted({s["day"] for s in scenes})
    X = np.full((len(days), NPX, NPX, 6), np.nan, dtype="float32")
    for i, day in enumerate(days):
        vs = np.stack([s["v"] for s in scenes if s["day"] == day])       # (n, 6, y, x)
        if len(vs) == 1:
            X[i] = np.moveaxis(vs[0], 0, -1)
        else:
            valid = np.isfinite(vs).all(axis=1, keepdims=True)
            num = np.where(valid, vs, 0.0).sum(axis=0)
            cnt = valid.sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                X[i] = np.moveaxis(np.where(cnt > 0, num / cnt, np.nan), 0, -1)
    with ProcessPoolExecutor(JOBS) as ex:
        G = np.stack(list(ex.map(gm_rows, [X[:, iy] for iy in range(NPX)], chunksize=4)))
    tt["geomediano_s"] = round(time.time() - t0, 1)

    # clima: celda CR2MET mas cercana al centro del pixel
    clat, clon = normal.latitude.values, normal.longitude.values
    ciy = np.abs(lat.ravel()[:, None] - clat[None, :]).argmin(axis=1)
    cix = np.abs(lon.ravel()[:, None] - clon[None, :]).argmin(axis=1)
    fields = bioclim(*(normal[v].transpose("month", "latitude", "longitude").values
                       for v in ("pr", "tmin", "tmax")))

    layers = {"lon": lon, "lat": lat}
    layers.update({v: terr[v] for v in TOPO})
    layers.update({b: fields[b][ciy, cix].reshape(NPX, NPX) for b in BIO})
    layers.update({c: G[..., 1 + j] for j, c in enumerate(GM)})

    tdir = OUT / tile
    tdir.mkdir(parents=True, exist_ok=True)
    tif = tdir / f"{tile}_{year}_predictors.tif"
    from affine import Affine
    # mismo lugar con el codigo del hemisferio sur: norte falso de 10,000,000 m
    tr_out = Affine(tr.a, tr.b, tr.c, tr.d, tr.e, tr.f + 1e7)
    with rasterio.open(tif, "w", driver="GTiff", height=NPX, width=NPX, count=len(COLS),
                       dtype="float32", crs=f"EPSG:{epsg + 100}", transform=tr_out,
                       nodata=np.nan, compress="deflate", predictor=3, tiled=True) as dst:
        for i, c in enumerate(COLS, 1):
            dst.write(np.asarray(layers[c], dtype="float32"), i)
            dst.set_band_description(i, c)
        dst.update_tags(tile=tile, target_year=year, window=f"{year - 1}-{year + 1}",
                        min_obs=gmod.MIN_OBS, clima="CR2MET 1991-2020, celda mas cercana",
                        procesamiento="src/biodiv/scsc_standard.py; c de SCS+C sobre la tesela")

    # paridad con las tablas de parcelas: el pixel de la tesela que contiene cada parcela
    col = np.rint((plots[f"xc_{epsg}"] - x[0]) / RES).astype(int)
    row = np.rint((y[0] - plots[f"yc_{epsg}"]) / RES).astype(int)
    inside = plots[(col >= 0) & (col < NPX) & (row >= 0) & (row < NPX)].copy()
    inside["row"], inside["col"] = row[inside.index], col[inside.index]
    at = pd.DataFrame({c: np.asarray(layers[c])[inside.row, inside.col] for c in COLS},
                      index=inside[ID].to_numpy())
    gm_tab = pd.read_parquet(DERIVED / "gm_center_standard.parquet").set_index(ID)
    par = {}
    same = inside.loc[inside.Year == year, ID]
    same = [p for p in same if p in gm_tab.index]
    d = (at.loc[same, GM] - gm_tab.loc[same, GM]).abs()
    par["reflectancia_anio_objetivo"] = dict(
        n=len(same), max_abs={c: float(d[c].max()) for c in GM},
        mediana_abs={c: float(d[c].median()) for c in GM})
    f_topo = DERIVED / "topography_standard.parquet"
    if f_topo.exists():
        topo = pd.read_parquet(f_topo).set_index(ID)
        ids = [p for p in inside[ID] if topo.utm_zone.get(p) == epsg - 32600]
        d = (at.loc[ids, TOPO] - topo.loc[ids, TOPO]).abs()
        par["topografia_misma_zona"] = dict(
            n=len(ids), n_otra_zona=int(len(inside) - len(ids)),
            max_abs={c: float(d[c].max()) for c in TOPO},
            mediana_abs={c: float(d[c].median()) for c in TOPO})
    clim = pd.read_parquet(DERIVED / "climate_bioclim_1991_2020.parquet").set_index(ID)
    d = (at.loc[inside[ID], BIO] - clim.loc[inside[ID], BIO]).abs()
    par["clima"] = dict(n=int(len(inside)), max_abs={c: float(d[c].max()) for c in BIO})
    pd.DataFrame({k: pd.Series(v["max_abs"]) for k, v in par.items()}).to_csv(tdir / "paridad.csv")

    info = dict(
        year=year, window=f"{year - 1}-{year + 1}", crs=f"EPSG:{epsg + 100}",
        transform=list(tr_out)[:6], n_px=NPX, bandas=COLS,
        escenas_en_el_indice=len(tasks), escenas_con_pixeles_claros=len(scenes),
        escenas_sin_archivo=missing, dias=len(days),
        sensores=pd.Series([s["sensor"] for s in scenes]).value_counts().to_dict(),
        escenas_de_otra_zona_utm=int(sum(not s["native"] for s in scenes)),
        frac_escenas_6_bandas_c_valido=float(np.mean([s["c_ok"].all() for s in scenes])),
        frac_c_valido_por_banda={b: float(np.mean([s["c_ok"][j] for s in scenes]))
                                 for j, b in enumerate(sc.BANDS)},
        frac_px_pendiente_gt5=float((terr["slope"] > sc.SLOPE_MIN).mean()),
        frac_px_llanos=float((terr["slope"] < s186.FLAT_SLOPE_DEG).mean()),
        px_enmascarados_il=int(sum(s["n_shadow"] for s in scenes)),
        frac_px_con_geomediano=float(np.isfinite(G[..., 1]).mean()),
        obs_claras_por_px_mediana=float(np.median(G[..., 0])),
        celdas_cr2met=len(set(zip(ciy.tolist(), cix.tolist()))),
        n_parcelas=int(len(inside)), paridad=par, tiempos=tt,
        geotiff=str(tif.relative_to(ROOT)), geotiff_MB=round(tif.stat().st_size / 1e6, 2))
    (tdir / "predictors.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print(f"{tile}: {tt} escenas={len(scenes)} dias={len(days)} "
          f"gm={info['frac_px_con_geomediano']:.3f} parcelas={len(inside)}", flush=True)
    return info


def main() -> None:
    import datacube
    import xarray as xr
    todo = [a for a in sys.argv[1:] if not a.startswith("--")] or list(TILES)
    dc = datacube.Datacube(app="tiles_standard")
    plots = sc.load_plots(DERIVED).reset_index(drop=True)
    normal = xr.open_dataset(DERIVED / "cr2met_normal_1991_2020.nc").load()
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "report.json"
    report = json.loads(f.read_text()) if f.exists() else {}
    for tile in todo:
        report[tile] = one_tile(dc, tile, plots, normal)
        f.write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
