#!/usr/bin/env python3
"""Topografia de las parcelas en el pixel nativo de Landsat que usa la reflectancia.

topography_unified.parquet (scripts/03) deriva el terreno en una grilla EPSG:32719 corrida
medio pixel respecto de la grilla nativa de Landsat. obs_center_standard.parquet lee la
reflectancia del pixel nativo que contiene la parcela, y su pendiente difiere de la de
topography_unified. Aca las ocho variables salen del mismo DEM que uso SCS+C
(biodiv.scsc_standard.load_dem: Copernicus GLO-30 remuestreado a la grilla nativa de la
zona UTM de la parcela), en el pixel de la parcela.

Las derivadas son las de terrain() de scripts/03 (tpi_radius = 3, res = 30, latitud de la
parcela), con la regla de terreno llano: con pendiente < 0.5 grados el aspecto es NaN,
northness = eastness = 0 y heat_load se calcula sin el termino del aspecto.

La zona UTM de la parcela es la 19 al este de 72 grados oeste y la 18 al oeste.

Salida: data/derived/topography_standard.parquet (PlotObservationID, las ocho variables,
aspect y utm_zone).

Uso:
    python scripts/186_topography_standard.py
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
sys.path.insert(0, str(ROOT / "src" / "biodiv"))
import scsc_standard as sc   # noqa: E402

VARS = ["elevation", "slope", "northness", "eastness", "heat_load", "tpi", "tri", "curvature"]
FLAT_SLOPE_DEG = 0.5
#: Media ventana sobre la que se derivan las variables; todas son locales (TPI de radio 3).
CROP = 20


def _s03():
    spec = importlib.util.spec_from_file_location(
        "s03", ROOT / "scripts" / "03_extract_topography.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def terrain_flat(elev: np.ndarray, lat_deg, s03=None) -> dict[str, np.ndarray]:
    """terrain() de scripts/03 con la regla de terreno llano. `lat_deg` puede ser un
    escalar o un arreglo con la forma de `elev`."""
    s03 = s03 or _s03()
    t = s03.terrain(elev, 30, lat_deg)
    flat = t["slope"] < FLAT_SLOPE_DEG
    slope_rad, lat_rad = np.radians(t["slope"].astype(float)), np.radians(np.abs(lat_deg))
    no_aspect = 0.339 + 0.808 * np.cos(lat_rad) * np.cos(slope_rad) \
        - 0.196 * np.sin(lat_rad) * np.sin(slope_rad)
    t["aspect"] = np.where(flat, np.nan, t["aspect"]).astype("float32")
    t["heat_load"] = np.where(flat, no_aspect, t["heat_load"]).astype("float32")
    t["northness"] = np.where(flat, 0.0, t["northness"]).astype("float32")
    t["eastness"] = np.where(flat, 0.0, t["eastness"]).astype("float32")
    return t


def one(args) -> dict:
    pid, xc, yc, epsg, lat = args
    elev = sc.load_dem(xc, yc, epsg)
    mid = elev.shape[0] // 2
    t = terrain_flat(elev[mid - CROP:mid + CROP + 1, mid - CROP:mid + CROP + 1], lat)
    row = {sc.ID: pid, **{v: float(t[v][CROP, CROP]) for v in VARS},
           "aspect": float(t["aspect"][CROP, CROP]), "utm_zone": epsg - 32600}
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    plots = sc.load_plots(DERIVED)
    epsg = np.where(plots.lon >= -72.0, 32619, 32618)
    jobs = [(pid, r[f"xc_{e}"], r[f"yc_{e}"], int(e), r["lat"])
            for pid, r, e in zip(plots[sc.ID], plots.to_dict("records"), epsg)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, jobs, chunksize=8))
    out = pd.DataFrame(rows)
    f = DERIVED / "topography_standard.parquet"
    out.to_parquet(f, index=False)
    print(f"-> {f} ({len(out)} filas); llanas (< {FLAT_SLOPE_DEG} grados): "
          f"{int((out.slope < FLAT_SLOPE_DEG).sum())}; NaN en las ocho variables: "
          f"{int(out[VARS].isna().sum().sum())}; zona 19: {int((out.utm_zone == 19).sum())}, "
          f"zona 18: {int((out.utm_zone == 18).sum())}")


if __name__ == "__main__":
    main()
