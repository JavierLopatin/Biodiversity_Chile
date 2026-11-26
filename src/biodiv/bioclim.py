"""The 19 standard bioclimatic variables from monthly climate normals.

Definitions follow WorldClim and CHELSA (Karger et al. 2017), so that the climate group has
the same variables in Chile (from CR2MET) as in sPlotOpen (from CHELSA). A quarter is three
consecutive months, with December followed by January. The monthly mean temperature is the
mean of tmin and tmax, because CR2MET has no daily mean.
"""
from __future__ import annotations

import numpy as np

NAMES = [f"clim_bio{i:02d}" for i in range(1, 20)]


def _quarters(x: np.ndarray, reduce) -> np.ndarray:
    """Statistic of every three consecutive months over a circular year, shaped (12, ...)."""
    return np.stack([reduce(x[[m % 12, (m + 1) % 12, (m + 2) % 12]], axis=0)
                     for m in range(12)])


def _at(values: np.ndarray, quarter: np.ndarray) -> np.ndarray:
    """Value of `values` (12, ...) at the quarter index chosen for every cell."""
    return np.take_along_axis(values, quarter[None], axis=0)[0]


def bioclim(pr: np.ndarray, tmin: np.ndarray, tmax: np.ndarray) -> dict[str, np.ndarray]:
    """bio1 to bio19 from monthly normals shaped (12, ...): precipitation totals in mm and
    minimum and maximum temperature in degrees C. A cell with a missing month is NaN."""
    tmean = 0.5 * (tmin + tmax)
    missing = ~np.isfinite(pr + tmin + tmax).all(axis=0)
    pr0, tmean0 = np.nan_to_num(pr), np.nan_to_num(tmean)       # argmax needs finite values
    pq, tq = _quarters(pr0, np.sum), _quarters(tmean0, np.mean)
    wettest, driest = pq.argmax(axis=0), pq.argmin(axis=0)
    warmest, coldest = tq.argmax(axis=0), tq.argmin(axis=0)
    bio2 = (tmax - tmin).mean(axis=0)
    bio5, bio6 = tmax.max(axis=0), tmin.min(axis=0)
    bio12 = pr.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        bio3 = np.where(bio5 > bio6, 100.0 * bio2 / (bio5 - bio6), np.nan)
        bio15 = np.where(bio12 > 0, 100.0 * pr.std(axis=0) / (bio12 / 12.0), np.nan)
    values = [tmean.mean(axis=0), bio2, bio3, 100.0 * tmean.std(axis=0), bio5, bio6,
              bio5 - bio6, _at(tq, wettest), _at(tq, driest), _at(tq, warmest),
              _at(tq, coldest), bio12, pr.max(axis=0), pr.min(axis=0), bio15,
              _at(pq, wettest), _at(pq, driest), _at(pq, warmest), _at(pq, coldest)]
    return {name: np.where(missing, np.nan, v) for name, v in zip(NAMES, values)}
