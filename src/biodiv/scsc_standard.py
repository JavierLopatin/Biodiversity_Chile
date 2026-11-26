"""Reflectancia del pixel de la parcela con el tratamiento de sPlotOpen, escena por escena.

El estandar es `scs_c` de Biodiversity_Global/src/bioglobal/landsat_ee.py. Por escena
Landsat 5, 7, 8 y 9 (Collection 2 Level-2), del 1 de enero del anio del censo - 1 al 31 de
diciembre del anio del censo + 1 (`Year` de plots_unified.parquet):

1. Mascara: QA_PIXEL bits 1 a 5 en 0, QA_RADSAT == 0 y las seis bandas en (0, 1) tras
   escalar.
2. SCS+C (Soenen et al. 2005) sobre la reflectancia nativa. IL = cos(s) cos(z) +
   sin(s) sin(z) cos(a - phi), con pendiente s y aspecto a del DEM Copernicus GLO-30 y el
   sol de los metadatos de la escena. c = k / m de la regresion rho = k + m IL sobre los
   pixeles del circulo de 5,000 m alrededor de la parcela, tomados cada 90 m, con
   NDVI > 0.2 (reflectancia sin corregir), IL > 0 y mascara valida. Una banda se corrige
   si m > 0 y c > 0. Con pendiente <= 5 grados el pixel queda sin corregir; con IL <= 0 y
   pendiente > 5 grados se enmascara.
3. Normalizacion a OLI de Landsat 5 y 7, despues de SCS+C. Landsat 8 y 9 no cambian.
4. Las lecturas del mismo dia se promedian y la mediana geometrica se calcula con
   biodiv.geomedian (MIN_OBS observaciones claras).

La extraccion sigue a datacube-notebooks/projects/change_detection/
1b_Extract_timeseries_scalable.ipynb: una tarea de Dask por escena, que abre cada archivo
de banda una vez y lee de la grilla nativa, sin remuestreo. La diferencia es que aqui cada
parcela necesita su ventana de 335 x 335 pixeles y no solo su pixel. QA_PIXEL se lee
primero en el pixel de la parcela y la ventana se lee solo si ese pixel esta despejado.

Earth Engine muestrea el circulo con reduceRegion(scale=90), que lee la piramide de 60 m.
Aca se toma un pixel nativo de 30 m de cada tres, sobre la malla que pasa por el pixel de
la parcela.

El modulo no importa nada del paquete para que `client.upload_file` lo pueda enviar a los
workers de dask-gateway. Las funciones que corren en los workers son `extract_scene` y las
que esta llama.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ID = "PlotObservationID"
BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
FILE_BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22"]
PRODUCTS = ["landsat5_c2l2_sr", "landsat7_c2l2_sr", "landsat8_c2l2_sr", "landsat9_c2l2_sr"]
SR_SCALE, SR_OFFSET = 2.75e-05, -0.2
RADIUS, STEP, SLOPE_MIN = 5000.0, 3, 5.0
#: Media ventana Landsat (335 x 335 px cubre el circulo de 5,000 m), media ventana del
#: terreno guardado y halo para derivar la pendiente sin efecto de borde.
HALF, T_HALF, HALO = 167, 200, 20
#: Grillas nativas de las escenas sobre Chile: zonas UTM 18 y 19 con codigo del hemisferio
#: norte, centros de pixel en multiplos de 30 m. El terreno se deriva en cada una.
ZONES = (32619, 32618)
#: rho_OLI = m * rho + k para TM y ETM+ (coeficientes de sPlotOpen, Collection 2).
OLI_M = np.array([0.9060, 0.9924, 0.9880, 1.0509, 1.0053, 0.9817])
OLI_K = np.array([-0.0050, -0.0035, -0.0055, -0.0045, -0.0031, 0.0020])
TM_ETM = ("landsat5", "landsat7")
#: QA_PIXEL bits 1 a 5: nube dilatada, cirro, nube, sombra, nieve. El bit 0 es relleno.
QA_BITS = 0b111110
#: Parcelas por tarea. Una escena con mas parcelas se reparte en varias tareas, con las
#: parcelas ordenadas por posicion para que las vecinas queden juntas.
CHUNK = 24
#: Lado maximo, en pixeles, de la caja que se lee de una vez para parcelas vecinas.
MAX_BOX = 1024
GDAL_OPTS = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                 CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF", GDAL_HTTP_MAX_RETRY=5,
                 GDAL_HTTP_RETRY_DELAY=1, GDAL_HTTP_MULTIPLEX="YES", GDAL_HTTP_VERSION=2)


# ------------------------------------------------------------------------------ parcelas

def load_plots(derived: Path):
    """Parcelas con su anio de censo y el centro de su pixel nativo en cada zona de ZONES."""
    import geopandas as gpd
    from pyproj import Transformer
    p = pd.read_parquet(Path(derived) / "plots_unified.parquet")[[ID, "lon", "lat", "Year"]]
    p["Year"] = p.Year.astype(int)
    for epsg in ZONES:
        x, y = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform(
            p.lon.to_numpy(), p.lat.to_numpy())
        # bordes de pixel en 15 + 30 k, centros en multiplos de 30
        p[f"xc_{epsg}"] = 30.0 * np.floor((x - 15.0) / 30.0) + 30.0
        p[f"yc_{epsg}"] = 30.0 * np.floor((y - 15.0) / 30.0) + 30.0
    return gpd.GeoDataFrame(p, geometry=gpd.points_from_xy(p.lon, p.lat), crs="EPSG:4326")


def terrain_file(work: Path, pid, epsg: int = 32619) -> Path:
    folder = "terrain" if epsg == 32619 else f"terrain_{epsg}"
    return Path(work) / folder / f"{str(pid).replace('/', '_')}.npz"


def terrain_jobs(plots, work: Path) -> list[tuple]:
    return [(pid, r[f"xc_{e}"], r[f"yc_{e}"], e, str(work))
            for e in ZONES for pid, r in zip(plots[ID], plots.to_dict("records"))]


def terrain_payload(work: Path, pid) -> np.ndarray:
    """Pendiente y aspecto de una parcela en la malla de 90 m de su ventana, por zona UTM.

    Forma (zonas, 2, 112, 112), float32, unos 200 KB. El pixel de la parcela es el centro
    de la malla. Es todo el terreno que usa una tarea: la regresion de c solo mira esa
    malla y la correccion solo el pixel de la parcela.
    """
    g = slice(T_HALF - HALF + HALF % STEP, T_HALF + HALF + 1, STEP)
    out = []
    for epsg in ZONES:
        with np.load(terrain_file(work, pid, epsg)) as z:
            out.append(np.stack([z["slope"][g, g], z["aspect"][g, g]]))
    return np.stack(out).astype("float32")


# ------------------------------------------------------------------------------- terreno

def slope_aspect(elev: np.ndarray, res: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Pendiente y aspecto en grados, con las formulas de scripts/03_extract_topography.py:
    aspecto desde el norte en sentido horario, hacia donde mira la ladera, NaN en llano."""
    dzdy, dzdx = np.gradient(elev, res, res)
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    aspect = (90.0 - np.degrees(np.arctan2(dzdy, -dzdx))) % 360.0
    return slope, np.where(slope < 0.5, np.nan, aspect)


def load_dem(xc: float, yc: float, epsg: int) -> np.ndarray:
    """Elevacion Copernicus GLO-30 remuestreada (bilineal) a la grilla nativa de Landsat de
    la zona `epsg`, en una caja fija de 2 (T_HALF + HALO) + 1 pixeles centrada en el pixel
    de la parcela. El pixel de la parcela queda en el centro del arreglo."""
    from affine import Affine
    from odc.geo.geobox import GeoBox
    from scipy import ndimage
    n_half = T_HALF + HALO
    n = 2 * n_half + 1
    gbox = GeoBox((n, n), Affine(30.0, 0.0, xc - n_half * 30.0 - 15.0,
                                 0.0, -30.0, yc + n_half * 30.0 + 15.0), f"EPSG:{epsg}")
    dem = _datacube().load(product="copernicus_dem_30", like=gbox, resampling="bilinear")
    if dem.sizes.get("time", 0):
        dem = dem.isel(time=0)
    elev = dem["elevation"].values.astype(float)
    elev = np.where(elev <= -1000, np.nan, elev)
    if np.isnan(elev).any() and not np.isnan(elev).all():
        elev = np.where(np.isnan(elev), ndimage.generic_filter(
            np.nan_to_num(elev), np.nanmean, size=3, mode="nearest"), elev)
    return elev


def build_terrain(args) -> str:
    """Pendiente y aspecto de una parcela sobre la grilla nativa, con extension fija.

    La extension depende solo de la parcela, asi el remuestreo bilineal del DEM da el mismo
    valor en cada corrida.
    """
    pid, xc, yc, epsg, work = args
    f = terrain_file(work, pid, epsg)
    if f.exists():
        return str(f)
    elev = load_dem(xc, yc, epsg)
    slope, aspect = slope_aspect(elev)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, slope=slope[HALO:-HALO, HALO:-HALO].astype("float32"),
                        aspect=aspect[HALO:-HALO, HALO:-HALO].astype("float32"))
    tmp.replace(f)
    return str(f)


@lru_cache(maxsize=1)
def _datacube():
    import datacube
    return datacube.Datacube(app="scsc_standard")


@lru_cache(maxsize=2048)
def _payload_from_disk(work: str, pid) -> np.ndarray:
    return terrain_payload(Path(work), pid)


def _identity(x):
    return x


# ------------------------------------------------------------------------- plan y lectura

def plan_tasks(dc, plots, year: int, work: Path) -> tuple[list[dict], dict]:
    """Una tarea por escena del anio y por bloque de CHUNK parcelas dentro de su huella.

    Entran las parcelas cuyo censo esta a un anio o menos de `year`.
    """
    import geopandas as gpd
    from odc.geo.geom import Geometry
    pl = plots[(plots.Year - year).abs() <= 1]
    tasks, counts = [], {}
    if not len(pl):
        return tasks, counts
    hull = Geometry(pl.union_all().convex_hull.buffer(0.01), crs=pl.crs)
    for product in PRODUCTS:
        datasets = dc.find_datasets(product=product, geopolygon=hull,
                                    time=(f"{year}-01-01", f"{year}-12-31"))
        counts[product.split("_")[0]] = len(datasets)
        if not datasets:
            continue
        foot = gpd.GeoDataFrame(
            {"ds_index": range(len(datasets))},
            geometry=[d.extent.to_crs(pl.crs).geom for d in datasets], crs=pl.crs)
        joined = gpd.sjoin(pl, foot, predicate="within")
        for ds_index, pts in joined.groupby("ds_index"):
            d = datasets[ds_index]
            props = d.metadata_doc["properties"]
            base = dict(
                time=pd.Timestamp(d.center_time).tz_localize(None),
                sensor=product.split("_")[0],
                scene=d.metadata_doc.get("label", str(d.id)),
                paths={b: _path(d, b) for b in FILE_BANDS + ["qa_pixel", "qa_radsat"]},
                sun_elevation=float(props["eo:sun_elevation"]),
                sun_azimuth=float(props["eo:sun_azimuth"]))
            pts = pts.assign(_k=(pts.xc_32619 // 30000).astype(int)).sort_values(
                ["_k", "yc_32619"])
            for i in range(0, len(pts), CHUNK):
                c = pts.iloc[i:i + CHUNK]
                tasks.append(dict(
                    base, ids=c[ID].to_numpy(), lon=c.lon.to_numpy(), lat=c.lat.to_numpy(),
                    centres={e: (c[f"xc_{e}"].to_numpy(), c[f"yc_{e}"].to_numpy())
                             for e in ZONES}, work=str(work)))
    return tasks, counts


def _path(d, band: str) -> str:
    path = d.measurements[band]["path"]
    return path if "://" in path else d.uris[0].rsplit("/", 1)[0] + "/" + path


def extract_scene(task: dict, terrain=None):
    """Una escena: filas corregidas y conteos, o el nombre de la escena si falta un archivo.

    `terrain` es la lista de `terrain_payload` de las parcelas de la tarea cuando los
    workers no ven el disco del pod (dask-gateway); sin el, cada worker los lee de
    `task["work"]`.
    """
    import rasterio
    if terrain is not None:
        task = dict(task, terrain=terrain)
    try:
        return read_scene(task)
    except rasterio.errors.RasterioIOError as e:
        if any(m in str(e) for m in ("404", "ObjectNotFound", "does not exist")):
            return task["scene"]
        raise


def _read_box(src, r0: int, c0: int, nr: int, nc: int) -> np.ndarray:
    """Caja de nr x nc pixeles desde (r0, c0); lo que cae fuera del archivo queda en 0."""
    from rasterio.windows import Window
    out = np.zeros((nr, nc), dtype=src.dtypes[0])
    ra, rb = max(r0, 0), min(r0 + nr, src.height)
    ca, cb = max(c0, 0), min(c0 + nc, src.width)
    if ra < rb and ca < cb:
        out[ra - r0:rb - r0, ca - c0:cb - c0] = src.read(
            1, window=Window(ca, ra, cb - ca, rb - ra))
    return out


def _boxes(rc: list[tuple[int, int]]) -> list[tuple[list[int], tuple[int, int, int, int]]]:
    """Agrupa parcelas cercanas de una escena en cajas de hasta MAX_BOX pixeles de lado.

    Las ventanas de parcelas vecinas se solapan, asi que cada caja se lee una sola vez por
    banda y de ella se recorta la ventana de cada parcela.
    """
    order = sorted(range(len(rc)), key=lambda k: (rc[k][0] // MAX_BOX, rc[k][1]))
    groups: list[tuple[list[int], list[int]]] = []
    for k in order:
        r, c = rc[k]
        for members, box in groups:
            r0, r1 = min(box[0], r - HALF), max(box[1], r + HALF + 1)
            c0, c1 = min(box[2], c - HALF), max(box[3], c + HALF + 1)
            if r1 - r0 <= MAX_BOX and c1 - c0 <= MAX_BOX:
                members.append(k)
                box[:] = [r0, r1, c0, c1]
                break
        else:
            groups.append(([k], [r - HALF, r + HALF + 1, c - HALF, c + HALF + 1]))
    return [(m, (b[0], b[2], b[1] - b[0], b[3] - b[2])) for m, b in groups]


def read_scene(task: dict):
    import rasterio
    from concurrent.futures import ThreadPoolExecutor
    from rasterio.session import AWSSession
    from rasterio.warp import transform
    session = AWSSession(requester_pays=True)
    rows_out = []
    count = {pid: [0, 0] for pid in task["ids"]}            # escenas con dato, IL <= 0
    z = np.radians(90.0 - task["sun_elevation"])
    phi = np.radians(task["sun_azimuth"])
    oli = task["sensor"] not in TM_ETM
    # QA_PIXEL en el pixel de cada parcela: decide que ventanas vale la pena leer
    with rasterio.Env(session, **GDAL_OPTS):
        with rasterio.open(task["paths"]["qa_pixel"]) as src:
            t, crs, epsg = src.transform, src.crs, src.crs.to_epsg()
            if epsg not in ZONES:
                raise ValueError(f"escena en EPSG:{epsg}, sin terreno derivado para esa zona")
            xs, ys = transform("EPSG:4326", crs, list(task["lon"]), list(task["lat"]))
            # El pixel de la parcela sale del centro calculado en load_plots, el mismo que
            # ancla el terreno. Recalcularlo aqui desde lon/lat puede caer en el pixel
            # vecino cuando la parcela esta justo sobre un borde de pixel.
            xc, yc = task["centres"][epsg]
            rc = [(int(round((t.f - y) / -t.e - 0.5)), int(round((x - t.c) / t.a - 0.5)))
                  for x, y in zip(xc, yc)]
            qa_pt = np.array([v[0] for v in src.sample(zip(xc, yc))])
    has_data = (qa_pt != 0) & ((qa_pt & 1) == 0)
    for pid in task["ids"][has_data]:
        count[pid][0] += 1
    todo = np.flatnonzero(has_data & ((qa_pt & QA_BITS) == 0))
    if not len(todo):
        return _result(task, rows_out, count)
    boxes = _boxes([rc[k] for k in todo])

    def read_band(b):
        # rasterio.Env vale solo para el hilo que lo abre: cada banda abre el suyo
        with rasterio.Env(session, **GDAL_OPTS):
            with rasterio.open(task["paths"][b]) as src:
                return [_read_box(src, *box) for _, box in boxes]

    names = FILE_BANDS + ["qa_pixel", "qa_radsat"]
    with ThreadPoolExecutor(len(names)) as pool:
        data = dict(zip(names, pool.map(read_band, names)))

    zi = ZONES.index(epsg)
    n = 2 * HALF + 1
    g = slice(HALF % STEP, None, STEP)
    mid = HALF // STEP                      # el pixel de la parcela dentro de la malla
    off = np.arange(-HALF, HALF + 1)[g]
    for bi, (members, (r0, c0, _, _)) in enumerate(boxes):
        for m in members:
            k = todo[m]
            row, col = rc[k]
            pid = task["ids"][k]
            win = (slice(row - HALF - r0, row - HALF - r0 + n),
                   slice(col - HALF - c0, col - HALF - c0 + n))
            r = np.stack([data[b][bi][win] for b in FILE_BANDS]).astype(float) \
                * SR_SCALE + SR_OFFSET
            ok = (((data["qa_pixel"][bi][win] & QA_BITS) == 0)
                  & (data["qa_radsat"][bi][win] == 0) & ((r > 0) & (r < 1)).all(axis=0))
            if not ok[HALF, HALF]:
                continue
            if abs(t.c + (col + 0.5) * t.a - xc[k]) > 0.01 or \
                    abs(t.f + (row + 0.5) * t.e - yc[k]) > 0.01:
                raise ValueError(f"{task['scene']}: el pixel de la parcela no coincide con "
                                 "la grilla del terreno")
            terr = (task["terrain"][k] if task.get("terrain") is not None
                    else _payload_from_disk(task["work"], pid))
            slope, aspect = terr[zi, 0].astype(float), terr[zi, 1].astype(float)
            # todo sobre la malla de 90 m que pasa por el pixel de la parcela
            rg, okg = r[:, g, g], ok[g, g]
            s, a = np.radians(slope), np.radians(np.nan_to_num(aspect))
            il = np.cos(s) * np.cos(z) + np.sin(s) * np.sin(z) * np.cos(a - phi)
            with np.errstate(divide="ignore", invalid="ignore"):
                ndvi = (rg[3] - rg[2]) / (rg[3] + rg[2])
            dx = t.c + (col + 0.5 + off) * t.a - xs[k]
            dy = t.f + (row + 0.5 + off) * t.e - ys[k]
            fit = okg & (ndvi > 0.2) & (il > 0)
            fit &= np.hypot(dx[None, :], dy[:, None]) <= RADIUS
            x = il[fit]
            c = np.full(6, np.nan)
            if x.size >= 2 and x.std() > 0:
                for j in range(6):
                    slope_j, k0 = np.polyfit(x, rg[j][fit], 1)
                    if slope_j > 0 and k0 / slope_j > 0:
                        c[j] = k0 / slope_j
            good = np.isfinite(c)
            v = r[:, HALF, HALF].copy()
            il_pt, slope_pt = il[mid, mid], slope[mid, mid]
            topo_ok = 0
            if slope_pt > SLOPE_MIN:
                if il_pt <= 0:
                    count[pid][1] += 1
                    continue
                v[good] *= (np.cos(s[mid, mid]) * np.cos(z) + c[good]) / (il_pt + c[good])
                topo_ok = int(good.sum())
            if not oli:
                v = OLI_M * v + OLI_K
            rows_out.append({
                ID: pid, "time": task["time"], "sensor": task["sensor"],
                "scene": task["scene"], **dict(zip(BANDS, v)), "IL": il_pt,
                "slope": slope_pt, "topo_ok": topo_ok,
                **{f"c_ok_{b}": bool(u) for b, u in zip(BANDS, good)},
                **{f"c_{b}": u for b, u in zip(BANDS, c)}, "n_fit": int(x.size),
                "sun_zenith": 90.0 - task["sun_elevation"],
                "sun_azimuth": task["sun_azimuth"], "epsg": epsg})
    return _result(task, rows_out, count)


def _result(task, rows_out, count):
    counts = pd.DataFrame({ID: list(count), "n_escenas": [v[0] for v in count.values()],
                           "n_il_mask": [v[1] for v in count.values()]})
    return pd.DataFrame(rows_out), counts


# ------------------------------------------------------------------------------- corrida

def hold_terrain(client, plots, year: int, work: Path, held: dict) -> dict:
    """Deja en el cluster el terreno de las parcelas activas en `year`.

    `held` (parcela -> future) se actualiza: se agregan las parcelas que faltan y se
    sueltan las que ya no tienen escenas por leer. Cada future es una tarea cuyo argumento
    es el arreglo, asi el scheduler lo conserva y lo puede rehacer si muere un worker. Con
    `client.scatter` los datos de un worker caido se pierden y sus tareas se cancelan.
    """
    need = list(plots.loc[(plots.Year - year).abs() <= 1, ID])
    keep = set(need)
    for pid in [p for p in held if p not in keep or held[p].status != "finished"]:
        del held[pid]
    for pid in need:
        if pid not in held:
            held[pid] = client.submit(_identity, terrain_payload(work, pid), pure=False,
                                      key=f"terrain-{pid}-{time.time_ns()}")
    return held


def run_year(client, dc, plots, year: int, work: Path, progress=None,
             terrain: dict | None = None) -> str:
    """Planifica, extrae y escribe un anio. Devuelve una linea de resumen.

    Con `terrain` (parcela -> future, de `hold_terrain`) las tareas reciben el terreno
    desde el cluster en vez de leerlo del disco.
    """
    from dask.distributed import as_completed
    work = Path(work)
    t0 = time.time()
    tasks, n_scenes = plan_tasks(dc, plots, year, work)
    if not tasks:
        (work / f"done_{year}.json").write_text(json.dumps(dict(year=year, tareas=0)))
        return f"{year}: sin escenas"
    t_plan = time.time() - t0
    if terrain is None:
        futures = client.map(extract_scene, tasks, retries=3, pure=False)
    else:
        futures = [client.submit(extract_scene, t, [terrain[pid] for pid in t["ids"]],
                                 retries=3, pure=False)
                   for t in tasks]
    rows, counts, missing, failed = [], [], [], 0
    it = as_completed(futures)
    for fut in (progress(it, total=len(futures), desc=str(year)) if progress else it):
        if fut.status == "error":
            failed += 1
        elif isinstance(res := fut.result(), str):
            missing.append(res)
        else:
            rows.append(res[0])
            counts.append(res[1])
        fut.release()
    if failed:
        return f"{year}: {failed} tareas fallaron tras los reintentos; no se escribio, repetir"
    rows = [r for r in rows if len(r)]
    if rows:
        pd.concat(rows, ignore_index=True).to_parquet(work / f"scenes_{year}.parquet", index=False)
    if counts:
        (pd.concat(counts).groupby(ID, as_index=False).sum()
           .to_parquet(work / f"counts_{year}.parquet", index=False))
    info = dict(year=year, tareas=len(tasks), escenas=n_scenes,
                pares=int(sum(len(t["ids"]) for t in tasks)),
                filas=int(sum(len(r) for r in rows)), sin_archivo=sorted(set(missing)),
                t_plan=round(t_plan, 1), t_total=round(time.time() - t0, 1))
    (work / f"done_{year}.json").write_text(json.dumps(info))
    return (f"{year}: {info['tareas']} tareas, {info['pares']} pares parcela-escena, "
            f"{info['filas']} observaciones claras, {len(info['sin_archivo'])} escenas sin "
            f"archivo, {info['t_total']:.0f} s")


def years_needed(plots) -> list[int]:
    last = pd.Timestamp.today().year
    return [y for y in range(int(plots.Year.min()) - 1, int(plots.Year.max()) + 2) if y <= last]


# ---------------------------------------------------------------------------------- tablas

def day_mean(o: pd.DataFrame) -> pd.DataFrame:
    """Promedia las lecturas del mismo dia de una parcela. `topo_ok` y las banderas de c
    quedan con el minimo de las escenas promediadas."""
    o = o.assign(day=o.time.dt.floor("D"))
    flags = [f"c_ok_{b}" for b in BANDS]
    agg = {**{c: "mean" for c in BANDS + ["IL", "slope", "sun_zenith", "sun_azimuth"]},
           "topo_ok": "min", **{f: "min" for f in flags}, "sensor": "first", "time": "first",
           "n_fit": "size"}
    d = o.groupby([ID, "day"], sort=True).agg(agg).reset_index().rename(
        columns={"n_fit": "n_escenas_dia"})
    return d.drop(columns="day")


def gm_row(args) -> dict:
    from biodiv import geomedian as gmod
    pid, X = args
    row = {ID: pid, "gm_count": float(len(X))}
    gm = gmod.geometric_median(X)
    for b, v in zip(gmod.BANDS, gm):
        row[f"gm_band_{b}"] = float(v)
    row.update({f"gm_{k}": v for k, v in
                gmod.indices_from_bands(dict(zip(gmod.BANDS, gm))).items()})
    row["gm_emad"], row["gm_smad"], row["gm_bcmad"] = gmod.mads(X, gm)
    return row


def finalize(work: Path, derived: Path, plots, suffix: str = "", workers: int = 8) -> dict:
    """Escribe obs_center_standard y gm_center_standard (con `suffix`) y devuelve el reporte."""
    from concurrent.futures import ProcessPoolExecutor
    from biodiv import geomedian as gmod
    assert gmod.BANDS == BANDS
    work, derived = Path(work), Path(derived)
    missing = [y for y in years_needed(plots) if not (work / f"done_{y}.json").exists()]
    if missing:
        raise SystemExit(f"faltan anios por extraer: {missing}")
    scenes = pd.concat([pd.read_parquet(f) for f in sorted(work.glob("scenes_*.parquet"))],
                       ignore_index=True)
    scenes = scenes[scenes[ID].isin(plots[ID])]
    counts = pd.concat([pd.read_parquet(f) for f in sorted(work.glob("counts_*.parquet"))])
    counts = counts[counts[ID].isin(plots[ID])].groupby(ID).sum()
    obs = day_mean(scenes)
    keep = [ID, "time", "sensor"] + BANDS + ["IL", "slope", "topo_ok"] + \
        [f"c_ok_{b}" for b in BANDS] + ["sun_zenith", "sun_azimuth", "n_escenas_dia"]
    obs[keep].to_parquet(derived / f"obs_center_standard{suffix}.parquet", index=False)

    tasks = [(pid, g[BANDS].to_numpy(float)) for pid, g in obs.groupby(ID)
             if len(g) >= gmod.MIN_OBS]
    with ProcessPoolExecutor(workers) as ex:
        gm = pd.DataFrame(list(ex.map(gm_row, tasks, chunksize=32)))
    ref = pd.read_parquet(derived / "gm_center_nc.parquet").columns.tolist()
    gm[ref].to_parquet(derived / f"gm_center_standard{suffix}.parquet", index=False)

    n_obs = obs.groupby(ID).size().reindex(plots[ID], fill_value=0)
    steep = scenes[scenes.slope > SLOPE_MIN]
    rep = dict(parcelas=int(len(plots)), parcelas_con_gm=int(len(gm)),
               obs_claras_mediana=float(n_obs.median()), obs_claras_min=int(n_obs.min()),
               obs_claras_max=int(n_obs.max()),
               escenas_con_dato_mediana=float(counts.n_escenas.reindex(
                   plots[ID], fill_value=0).median()),
               escenas_claras_pendiente_gt5=int(len(steep)),
               frac_6_bandas_pendiente_gt5=float((steep.topo_ok == 6).mean()),
               frac_c_valido_por_banda={b: float(scenes[f"c_ok_{b}"].mean()) for b in BANDS},
               escenas_enmascaradas_il=int(counts.n_il_mask.sum()),
               frac_escenas_zona_19=float((scenes.epsg == 32619).mean()))
    (work / f"reporte{suffix}.json").write_text(json.dumps(rep, indent=1))
    return rep
