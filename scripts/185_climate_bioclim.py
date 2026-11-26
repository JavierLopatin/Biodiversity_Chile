#!/usr/bin/env python3
"""Normal mensual nacional de CR2MET y las 19 variables bioclimaticas por parcela.

El grupo de clima de Chile usa las mismas variables que sPlotOpen (bio1 a bio19, WorldClim
y CHELSA), calculadas con biodiv.bioclim sobre la normal mensual de CR2MET. La normal se
calcula una vez para toda la grilla y sirve a las parcelas y a las teselas de los mapas.

Por anio: precipitacion mensual total y medias mensuales de tmin y tmax. Un mes de una
celda con menos del 90% de sus dias de calendario validos queda NaN en esa variable, la
regla de scripts/22 (MIN_DAY_FRAC) aplicada aqui tambien a la temperatura. La normal es la
media de los anios; una celda con algun mes-anio NaN queda NaN.

Salidas:
    data/derived/cr2met_normal_<inicio>_<fin>.nc        pr, tmin, tmax (month, latitude, longitude)
    data/derived/climate_bioclim_<inicio>_<fin>.parquet PlotObservationID, clim_bio01..19

Uso:
    python scripts/185_climate_bioclim.py --start 1991 --end 2020
"""
from __future__ import annotations

import argparse
import calendar
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
sys.path.insert(0, str(ROOT / "src"))
from biodiv.bioclim import NAMES, bioclim   # noqa: E402

ID = "PlotObservationID"
MIN_DAY_FRAC = 0.9
VARS = ["pr", "tmin", "tmax"]


def year_fields(year: int) -> xr.Dataset:
    import datacube
    dc = datacube.Datacube(app="climate_bioclim")
    ds = dc.load(product="cr2met", time=(f"{year}-01-01", f"{year}-12-31"), measurements=VARS)
    n_cal = 366 if calendar.isleap(year) else 365
    if ds.sizes.get("time", 0) != n_cal:
        raise SystemExit(f"CR2MET {year}: {ds.sizes.get('time', 0)} fechas de {n_cal}")
    g = ds.groupby("time.month")
    out = xr.Dataset({"pr": g.sum("time")["pr"], "tmin": g.mean("time")["tmin"],
                      "tmax": g.mean("time")["tmax"]})
    n_days = xr.DataArray([calendar.monthrange(year, m)[1] for m in range(1, 13)],
                          dims="month", coords={"month": out.month})
    for v in VARS:
        valid = ds[v].notnull().groupby("time.month").sum("time")
        out[v] = out[v].where(valid >= MIN_DAY_FRAC * n_days)
        out[f"{v}_frac"] = (valid / n_days).astype("float32")
    out = out.drop_vars([c for c in out.coords if c not in ("month", "latitude", "longitude")])
    return out.load()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, default=1991)
    ap.add_argument("--end", type=int, default=2020)
    ap.add_argument("--workers", type=int, default=6, help="procesos, uno por anio")
    a = ap.parse_args()
    tag = f"{a.start}_{a.end}"
    f_nc = DERIVED / f"cr2met_normal_{tag}.nc"
    years = list(range(a.start, a.end + 1))

    if f_nc.exists():
        normal = xr.open_dataset(f_nc).load()
        print(f"normal ya calculada: {f_nc}")
    else:
        parts, t0 = [], time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            for i, (y, part) in enumerate(zip(years, ex.map(year_fields, years)), 1):
                parts.append(part)
                print(f"  {y} ({i}/{len(years)}) {time.time() - t0:.0f} s", flush=True)
        allp = xr.concat(parts, dim=pd.Index(years, name="year"))
        normal = allp[VARS].mean("year", skipna=False)
        # celdas con dato en algun mes-anio: la tierra de la grilla
        land = allp["pr_frac"].max(["year", "month"]) > 0
        for v in VARS:
            frac = allp[f"{v}_frac"].where(land)
            normal[f"{v}_min_day_frac"] = frac.min(["year", "month"])
            print(f"{v}: fraccion minima de dias validos en tierra "
                  f"{float(frac.min()):.3f}; meses-anio-celda bajo {MIN_DAY_FRAC}: "
                  f"{int((frac < MIN_DAY_FRAC).sum())}")
        normal.attrs.update(source="CR2MET, Data Cube Chile (producto cr2met)",
                            period=f"{a.start}-{a.end}", min_day_frac=MIN_DAY_FRAC,
                            units="pr: mm por mes; tmin, tmax: grados C")
        normal.to_netcdf(f_nc)
        print(f"-> {f_nc}")

    pr, tmin, tmax = (normal[v].transpose("month", "latitude", "longitude").values
                      for v in VARS)
    fields = bioclim(pr, tmin, tmax)
    plots = pd.read_parquet(DERIVED / "plots_unified.parquet")
    lat, lon = normal.latitude.values, normal.longitude.values
    iy = np.abs(plots.lat.to_numpy()[:, None] - lat[None, :]).argmin(axis=1)
    ix = np.abs(plots.lon.to_numpy()[:, None] - lon[None, :]).argmin(axis=1)
    out = pd.DataFrame({ID: plots[ID].to_numpy()})
    for name in NAMES:
        out[name] = fields[name][iy, ix]
    f_out = DERIVED / f"climate_bioclim_{tag}.parquet"
    out.to_parquet(f_out, index=False)
    print(f"grilla {len(lat)} x {len(lon)}; celdas ocupadas "
          f"{len(set(zip(iy.tolist(), ix.tolist())))}; NaN {int(out[NAMES].isna().sum().sum())}")
    print(f"-> {f_out} ({len(out)} filas)")
    print(out[NAMES].describe().T.to_string(float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
