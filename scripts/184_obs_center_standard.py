#!/usr/bin/env python3
"""Reflectancia del pixel de la parcela con el tratamiento de sPlotOpen.

La cadena (mascara, SCS+C por escena con c del circulo de 5,000 m, normalizacion de TM y
ETM+ a OLI, promedio por dia, mediana geometrica) esta descrita e implementada en
src/biodiv/scsc_standard.py. Este script es su linea de comandos; el notebook
notebooks/14_obs_center_standard.ipynb corre las mismas etapas.

Etapas:
    terrain   pendiente y aspecto por parcela sobre la grilla nativa (necesita el cubo)
    extract   una tarea de Dask por escena, un archivo por anio, reanudable
    finalize  data/derived/obs_center_standard.parquet y gm_center_standard.parquet

Los archivos intermedios quedan en data/derived/standard_work/.

Uso:
    python scripts/184_obs_center_standard.py terrain
    python scripts/184_obs_center_standard.py extract
    python scripts/184_obs_center_standard.py finalize
    python scripts/184_obs_center_standard.py extract --plots ID1 ID2 --work /tmp/prueba
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "biodiv"))
import scsc_standard as sc   # noqa: E402  (sin paquete, como lo reciben los workers)


def select(a):
    plots = sc.load_plots(DERIVED)
    if a.plots:
        plots = plots[plots[sc.ID].astype(str).isin(a.plots)]
    return plots


def terrain(a) -> None:
    plots = select(a)
    jobs = sc.terrain_jobs(plots, a.work)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for k, _ in enumerate(ex.map(sc.build_terrain, jobs, chunksize=8), 1):
            if k % 200 == 0 or k == len(jobs):
                print(f"terreno {k}/{len(jobs)} {time.time() - t0:.0f} s", flush=True)


def extract(a) -> None:
    import datacube
    from dask.distributed import Client, LocalCluster
    plots = select(a)
    lacking = [p for p in plots[sc.ID] for e in sc.ZONES
               if not sc.terrain_file(a.work, p, e).exists()]
    if lacking:
        raise SystemExit(f"{len(lacking)} parcelas sin terreno; correr la etapa terrain")
    if a.gateway:
        # como en 1b_Extract_timeseries_scalable.ipynb: workers chicos y muchos. Las
        # opciones del cluster llevan credenciales y no se imprimen.
        from dask_gateway import Gateway
        gateway = Gateway()
        clusters = gateway.list_clusters()
        if clusters:
            cluster = gateway.connect(clusters[0].name)
        else:
            options = gateway.cluster_options()
            options.worker_cores = 2
            options.worker_threads = a.threads
            options.worker_memory = 4
            options.easi_user_allocation = a.allocation
            cluster = gateway.new_cluster(options)
        cluster.scale(a.workers)
        client = cluster.get_client()
        client.wait_for_workers(a.workers)
        client.upload_file(str(ROOT / "src" / "biodiv" / "scsc_standard.py"))
        print(f"panel de dask: {cluster.dashboard_link}", flush=True)
    else:
        cluster = LocalCluster(n_workers=a.workers, threads_per_worker=a.threads,
                               dashboard_address=None)
        client = Client(cluster)
    held = {} if (a.gateway or a.scatter) else None
    dc = datacube.Datacube(app="obs_center_standard")
    years = sc.years_needed(plots)
    print(f"{len(plots):,} parcelas, anios {years[0]} a {years[-1]}", flush=True)
    for year in (a.years or years):
        if (Path(a.work) / f"done_{year}.json").exists() and not a.redo:
            print(f"{year}: ya hecho")
            continue
        if held is not None:
            sc.hold_terrain(client, plots, year, a.work, held)
        print(sc.run_year(client, dc, plots, year, a.work, terrain=held), flush=True)
    client.close()
    cluster.shutdown() if a.gateway else cluster.close()


def finalize(a) -> None:
    rep = sc.finalize(a.work, DERIVED, select(a), suffix=a.suffix, workers=a.workers)
    print(json.dumps(rep, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["terrain", "extract", "finalize"])
    ap.add_argument("--plots", nargs="*", help="solo estas parcelas (pruebas)")
    ap.add_argument("--work", default=str(DERIVED / "standard_work"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--gateway", action="store_true",
                    help="extract: cluster de dask-gateway en vez del local")
    ap.add_argument("--allocation", default="UAI", help="asignacion del gateway")
    ap.add_argument("--scatter", action="store_true",
                    help="extract: enviar el terreno por el cluster, como con el gateway")
    ap.add_argument("--years", nargs="*", type=int, help="extract: solo estos anios")
    ap.add_argument("--redo", action="store_true", help="extract: repetir anios ya hechos")
    ap.add_argument("--suffix", default="", help="finalize: sufijo de las tablas de salida")
    a = ap.parse_args()
    Path(a.work).mkdir(parents=True, exist_ok=True)
    {"terrain": terrain, "extract": extract, "finalize": finalize}[a.cmd](a)


if __name__ == "__main__":
    main()
