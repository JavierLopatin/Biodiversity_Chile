#!/usr/bin/env python3
"""Nested predictor ladder by sampling-density class, under random and spatial-block CV.

Question: does the gain in accuracy that reflectance adds to a model depend on how densely
the plots are sampled, and does the answer change with the cross-validation protocol?

Design
------
Four nested predictor sets are fitted with random forests:

    position                        longitude, latitude, elevation, log plot area
    position+climate                + climate normals and terrain variables
    position+reflectance            + Landsat reflectance summaries
    position+climate+reflectance    all of the above

Each set is scored out of fold under two protocols: 5 random folds, and 5 folds of whole
20 km blocks. The fold generator is seeded by (response, draw) only, so the four sets are
scored on identical folds. `max_features` is chosen inside every outer fold from GRID, by an
inner 3-fold validation over blocks of the training plots (seeded by the outer fold index).
The inner validation uses blocks under both protocols, so the two protocols differ only in
how the outer folds are drawn.

Plots are grouped into five classes of distance to the nearest plot, computed over all plots
with predictors (plots at the same coordinates are at distance 0). Plots with a missing
predictor in any set are left out of all sets. R2 is computed within each class against the
class mean, and a gain is the difference in R2 between two nested sets.

Inputs (data/derived/)
----------------------
    gm_center_nc.parquet, climate_unified.parquet, topography_unified.parquet,
    plots_unified.parquet, and the response tables listed in RESPONSE_FILES.
The responses are those reported in the paper, `biodiv.facetas_paper.ORDEN`.

Outputs (results/tables/)
-------------------------
    ladder_by_density_{suffix}.csv         R2 under each protocol, per response, predictor
                                           set, density class and draw
    ladder_gain_by_density_{suffix}.csv    gain per step, protocol, response and class
                                           (R2 averaged over draws first)
    ladder_by_density_{suffix}.json        settings, predictor lists and library versions

Reproducibility: forests are fitted with a fixed seed and do not depend on `--jobs`. With
more than one job scikit-learn sums tree predictions in thread order, so R2 can differ in
the last decimal places between runs; use `--jobs 1` for bitwise-identical output.

Usage
-----
    python scripts/182_ladder_by_density.py [--draws 3] [--jobs -2] [--suffix tuned]
    python scripts/182_ladder_by_density.py --draws 1 --responses 1 --suffix smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
TABLES = ROOT / "results" / "tables"
sys.path.insert(0, str(ROOT / "src"))
from biodiv import facetas_paper as FP          # noqa: E402  (reported responses, in order)
from biodiv.cv import add_block_key             # noqa: E402  (the project's block grid)

ID = "PlotObservationID"
PLOT_COLUMNS = [ID, "lon", "lat", "X_m", "Y_m", "source", "PlotSize_m2"]
BLOCK_KM = 20.0
DENSITY_BINS = [0.0, 0.5, 1.0, 2.0, 5.0, np.inf]      # km to the nearest plot
DENSITY_LABELS = ["<0.5", "0.5-1", "1-2", "2-5", ">5"]
MIN_PLOTS = 60                                        # per class, to report an R2
OUTER_FOLDS, TREES, MIN_SAMPLES_LEAF = 5, 300, 2
GRID, INNER_FOLDS, INNER_TREES = (0.15, 0.33, 0.6, 1.0), 3, 100
PROTOCOLS = ("random", "block")
STEPS = {
    "climate_over_position": ("position+climate", "position"),
    "reflectance_over_position": ("position+reflectance", "position"),
    "reflectance_over_position_and_climate": ("position+climate+reflectance",
                                              "position+climate"),
}
RESPONSE_FILES = {
    "hill_q0_unified": "unified_diversity_responses_woody.parquet",
    "lcbd_pa_unified": "unified_diversity_responses_woody.parquet",
    "lcbd_freq_unified": "unified_diversity_responses_woody.parquet",
    **{f"isomap{i}_pa_unified": "unified_diversity_responses_woody.parquet" for i in (1, 2, 3)},
    "lcbd_count_sorensen": "lcbd_count_sorensen_unified_padded_woody.parquet",
    **{f"td_inext_q{q}": "td_inext_coverage_unified_padded_woody.parquet" for q in (0, 1, 2)},
    **{f"pd_inext_q{q}": "pd_inext_coverage_unified_padded_woody.parquet" for q in (0, 1, 2)},
    "mpd_unified": "unified_phylo_responses_woody.parquet",
    "mntd_unified": "unified_phylo_responses_woody.parquet",
    "ses_pd_unified": "unified_phylo_responses_woody.parquet",
}


def load_data() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Plots with predictors, responses, density class and block; and the predictor sets."""
    reflectance = pd.read_parquet(DERIVED / "gm_center_nc.parquet")
    climate = pd.read_parquet(DERIVED / "climate_unified.parquet")
    terrain = (pd.read_parquet(DERIVED / "topography_unified.parquet")
               .rename(columns={"plot_id": ID}))
    plots = pd.read_parquet(DERIVED / "plots_unified.parquet")[PLOT_COLUMNS]
    d = reflectance.merge(climate, on=ID).merge(terrain, on=ID).merge(plots, on=ID)
    for response in FP.ORDEN:
        table = pd.read_parquet(DERIVED / RESPONSE_FILES[response], columns=[ID, response])
        d = d.merge(table, on=ID, how="left")

    # Predictor blocks are defined by the file they come from; the order of the columns in
    # each file is kept, because a forest with max_features < 1 depends on it.
    refl = [c for c in reflectance.columns if c != ID]
    clim = [c for c in climate.columns if c != ID]
    topo = [c for c in terrain.columns if c not in (ID, "elevation")]
    assert all(c.startswith("gm_") for c in refl) and all(c.startswith("clim_") for c in clim)
    assert d.PlotSize_m2.notna().all(), "plot area is a predictor and must be known"
    d["log_area"] = np.log10(d.PlotSize_m2.to_numpy(float))
    position = ["lon", "lat", "elevation"]
    sets = {
        "position": position + ["log_area"],
        "position+climate": position + clim + topo + ["log_area"],
        "position+reflectance": position + refl + ["log_area"],
        "position+climate+reflectance": position + clim + topo + refl + ["log_area"],
    }

    xy = d[["X_m", "Y_m"]].to_numpy(float)
    nearest_km = cKDTree(xy).query(xy, k=2)[0][:, 1] / 1000.0      # k=1 is the plot itself
    d["density_class"] = pd.cut(nearest_km, bins=DENSITY_BINS, labels=DENSITY_LABELS,
                                right=False)
    d["block"] = add_block_key(d, BLOCK_KM, "X_m", "Y_m")
    return d, sets


def fold_rng(response: str, draw: int) -> np.random.Generator:
    """Generator seeded by the response and the draw only, never by the predictor set or the
    protocol, so that all sets are scored on the same folds."""
    h = hashlib.blake2b(f"{response}|{draw}".encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "big"))


def forest(max_features: float, trees: int, jobs: int) -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=trees, min_samples_leaf=MIN_SAMPLES_LEAF,
                                 max_features=max_features, n_jobs=jobs, random_state=0)


def folds_of_blocks(block: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Assign whole blocks to k folds."""
    unique = pd.unique(block)
    return pd.Series(block).map(dict(zip(unique, rng.permutation(len(unique)) % k))).to_numpy()


def choose_max_features(X, y, block, jobs: int, seed: int) -> float:
    """Value of GRID with the lowest squared error in an inner validation over blocks."""
    inner = folds_of_blocks(block, INNER_FOLDS, np.random.default_rng(seed))
    sse = np.zeros(len(GRID))
    for g in range(INNER_FOLDS):
        test = inner == g
        X_train, y_train, X_test, y_test = X[~test], y[~test], X[test], y[test]
        for i, max_features in enumerate(GRID):
            p = forest(max_features, INNER_TREES, jobs).fit(X_train, y_train).predict(X_test)
            sse[i] += float(((p - y_test) ** 2).sum())
    return GRID[int(np.argmin(sse))]


def out_of_fold(X, y, block, rng, jobs: int, protocol: str) -> np.ndarray:
    """Out-of-fold predictions for every plot under the given protocol."""
    if protocol == "random":
        fold = rng.integers(0, OUTER_FOLDS, len(y))
    else:
        fold = folds_of_blocks(block, OUTER_FOLDS, rng)
    pred = np.empty(len(y))
    for f in range(OUTER_FOLDS):
        test = fold == f
        max_features = choose_max_features(X[~test], y[~test], block[~test], jobs, seed=f)
        pred[test] = forest(max_features, TREES, jobs).fit(X[~test], y[~test]).predict(X[test])
    return pred


def r2(obs, pred) -> float:
    return float(1 - ((pred - obs) ** 2).sum() / ((obs - obs.mean()) ** 2).sum())


def gains(scores: pd.DataFrame) -> pd.DataFrame:
    """R2 difference between nested sets, per response, class and protocol."""
    mean = (scores.groupby(["response", "density_class", "predictor_set"], observed=True)
            [[f"r2_{p}" for p in PROTOCOLS]].mean().unstack("predictor_set"))
    rows = []
    for step, (larger, smaller) in STEPS.items():
        for protocol in PROTOCOLS:
            g = (mean[f"r2_{protocol}", larger] - mean[f"r2_{protocol}", smaller]).rename("gain")
            rows.append(g.reset_index().assign(step=step, protocol=protocol))
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=-2,
                    help="threads per forest, scikit-learn convention (-2 = all cores but one)")
    ap.add_argument("--responses", type=int, default=0,
                    help="run only the first N responses (smoke test); 0 = all")
    ap.add_argument("--suffix", default="tuned", help="tag of the output files")
    a = ap.parse_args()
    out = TABLES / f"ladder_by_density_{a.suffix}"

    d, sets = load_data()
    responses = FP.ORDEN[:a.responses] if a.responses else FP.ORDEN
    X = {name: d[cols].to_numpy(float) for name, cols in sets.items()}
    complete = np.all([np.isfinite(x).all(1) for x in X.values()], axis=0)
    out.with_suffix(".json").write_text(json.dumps(dict(
        arguments=vars(a), n_plots=len(d), responses=list(responses), block_km=BLOCK_KM,
        density_bins_km=[str(b) for b in DENSITY_BINS], min_plots_per_class=MIN_PLOTS,
        outer_folds=OUTER_FOLDS, trees=TREES, min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features_grid=GRID, inner_folds=INNER_FOLDS, inner_trees=INNER_TREES,
        forest_random_state=0, predictor_sets=sets,
        versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                      pandas=pd.__version__, sklearn=sklearn.__version__)), indent=1))
    print(f"{len(d)} plots, {len(responses)} responses, {a.draws} draws")
    for name, cols in sets.items():
        print(f"  {name:30s} {len(cols):3d} predictors")
    print(d.groupby(["density_class", "source"], observed=True).size().unstack(fill_value=0))

    rows, t0 = [], time.time()
    for i, response in enumerate(responses, 1):
        idx = np.flatnonzero(complete & d[response].notna().to_numpy())
        y = d[response].to_numpy(float)[idx]
        block = d.block.to_numpy()[idx]
        density = d.density_class.to_numpy()[idx]
        for draw in range(a.draws):
            pred = {(name, protocol): out_of_fold(X[name][idx], y, block,
                                                  fold_rng(response, draw), a.jobs, protocol)
                    for name in sets for protocol in PROTOCOLS}
            for label in DENSITY_LABELS:
                m = density == label
                if m.sum() < MIN_PLOTS:
                    continue
                for name in sets:
                    rows.append(dict(
                        response=response, predictor_set=name, density_class=label,
                        draw=draw, n_plots=int(m.sum()),
                        **{f"r2_{p}": r2(y[m], pred[name, p][m]) for p in PROTOCOLS}))
        pd.DataFrame(rows).to_csv(out.with_suffix(".csv"), index=False)   # saved per response
        print(f"  [{i}/{len(responses)}] {response:24s} {time.time() - t0:6.0f} s", flush=True)

    g = gains(pd.DataFrame(rows))
    out_gains = TABLES / f"ladder_gain_by_density_{a.suffix}.csv"
    g.to_csv(out_gains, index=False)
    print("\nMEDIAN GAIN ACROSS RESPONSES, BY STEP, PROTOCOL AND DENSITY CLASS")
    print(g.pivot_table(index=["step", "protocol"], columns="density_class", values="gain",
                        aggfunc="median")[DENSITY_LABELS].round(3).to_string())
    print(f"\n-> {out.with_suffix('.csv')}\n-> {out_gains}\n-> {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
