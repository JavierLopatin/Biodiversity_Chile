#!/usr/bin/env python3
# ---
# Source for `notebooks/13_landtrendr_puntos.ipynb`.
#
#     python notebooks/build_notebook.py notebooks/13_landtrendr_puntos.py
#
# Edit the .py, never the .ipynb.
# ---

# %% [markdown]
# # LandTrendr Chile: exploración de los puntos de muestreo
#
# Revisa la muestra estratificada de `scripts/landtrendr_muestreo.py`: 5000 píxeles de
# bosque nativo y matorral (MapBiomas 2000), con y sin cambio, ~104 por estrato
# región x cobertura x estado.
#
# | | |
# |---|---|
# | puntos | `data/landtrendr_chile/muestreo/puntos_muestreo.gpkg` (y `.csv`) |
# | estratos | `data/landtrendr_chile/muestreo/resumen_estratos.csv` |
# | capas 30 m | `data/landtrendr_chile/productos/` (`scripts/landtrendr_productos.py`) |
# | segmentos LandTrendr | `data/landtrendr_chile/LT_Chile.vrt` (36 bandas) |
#
# * **cambio:** el píxel tiene mayor perturbación abrupta (`yod`).
# * **sin cambio:** ninguna perturbación abrupta en toda la serie (`n_eventos = 0`).
# * Solo píxeles con la ventana de 3 x 3 homogénea en cobertura y estado.
# * `peso_ha` = superficie elegible del estrato / puntos del estrato.
#
# Al final se exporta un KML para revisar los puntos en Google Earth.

# %%
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy.spatial import cKDTree

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
LT = ROOT / "data" / "landtrendr_chile"
SMP = LT / "muestreo"
PROD = LT / "productos"
FIGS = SMP / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

NODATA, N_SEG = -32768, 6
EDGE_YEARS = (2001, 2002)
COVER = ["sin dato", "bosque nativo", "plantación", "matorral", "pastizal/estepa", "humedal",
         "agrícola/pradera", "urbano", "sin vegetación/agua/hielo"]
COVER_COLORS = ["#cccccc", "#1f6f3a", "#a0522d", "#9bbf4c", "#e3d18a", "#4fa3c7",
                "#f2b6c6", "#c0392b", "#888888"]
SHORT = {
    "Coquimbo": "Coquimbo", "Valparaiso": "Valparaíso", "Metropolitana_De_Santiago": "Metropolitana",
    "Libertador_Bernardo_O_Higgins": "O'Higgins", "Maule": "Maule", "Nuble": "Ñuble",
    "Bio_Bio": "Biobío", "La_Araucania": "Araucanía", "Los_Rios": "Los Ríos",
    "Los_Lagos": "Los Lagos", "Aysen_Del_Gral_Ibanez_Del_Campo": "Aysén",
    "Magallanes_Y_Antartica_Chilena": "Magallanes",
}
STATUS_COLORS = {"cambio": "tab:red", "sin cambio": "tab:blue"}

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# %% [markdown]
# ## 1. Carga

# %%
pts = gpd.read_file(SMP / "puntos_muestreo.gpkg").to_crs("EPSG:32719")
pts["reg"] = pd.Categorical(pts.region.map(SHORT), categories=list(SHORT.values()), ordered=True)
pts["estrato"] = pts.cobertura_2000 + " / " + pts.estado
regions = gpd.read_file(PROD / "regiones_gaul2025.gpkg").to_crs("EPSG:32719")
print(len(pts), "puntos,", pts.estrato.nunique() * pts.reg.nunique(), "estratos")
pts.drop(columns="geometry").head()

# %% [markdown]
# Puntos por estrato y superficie elegible que representa cada uno.

# %%
tab = pts.pivot_table(index="reg", columns=["cobertura_2000", "estado"], values="id",
                      aggfunc="size", observed=True)
area = pts.groupby(["reg", "cobertura_2000", "estado"], observed=True).peso_ha.sum().unstack([1, 2])
display(tab)
(area / 1e3).round(1).rename_axis(columns=["cobertura (kha elegibles)", "estado"])

# %% [markdown]
# ## 2. Dónde están
#
# Chile es largo: tres franjas norte-centro-sur, cada una con su propia escala.

# %%
bands = [("Coquimbo a Ñuble", -29.0, -37.0), ("Biobío a Los Lagos", -36.5, -44.0),
         ("Aysén y Magallanes", -43.5, -56.5)]
ll = pts.to_crs("EPSG:4326")
reg_ll = regions.to_crs("EPSG:4326")
fig, axs = plt.subplots(1, 3, figsize=(14, 9))
for ax, (title, n, s) in zip(axs, bands):
    sub = ll[(ll.lat <= n) & (ll.lat >= s)]
    reg_ll.boundary.plot(ax=ax, color="0.6", lw=0.4)
    for (cov, est), d in sub.groupby(["cobertura_2000", "estado"]):
        ax.scatter(d.lon, d.lat, s=5, color=STATUS_COLORS[est],
                   marker="o" if cov == "bosque nativo" else "^", alpha=0.7,
                   label=f"{cov} / {est}")
    ax.set_ylim(s, n); ax.set_xlim(sub.lon.min() - 0.5, sub.lon.max() + 0.5)
    ax.set_aspect(1 / np.cos(np.deg2rad((n + s) / 2))); ax.set_title(title)
axs[0].legend(fontsize=7, frameon=False, loc="lower left", markerscale=2)
plt.tight_layout(); plt.savefig(FIGS / "mapa_puntos.png", dpi=200)

# %% [markdown]
# ### ¿Hay agrupamiento espacial?
#
# Distancia al vecino más cercano dentro del mismo estrato, comparada con la esperada si
# los puntos estuvieran repartidos al azar sobre la superficie elegible
# (0.5 / sqrt(densidad), Clark-Evans). R < 1 indica puntos más juntos que al azar, lo
# esperable cuando el estrato es pequeño y concentrado (p. ej. matorral con cambio en Los Ríos).

# %%
rows = []
for (reg, cov, est), d in pts.groupby(["reg", "cobertura_2000", "estado"], observed=True):
    xy = np.c_[d.geometry.x, d.geometry.y]
    dist, _ = cKDTree(xy).query(xy, k=2)
    nn = dist[:, 1]
    a_m2 = d.pix_estrato.iloc[0] * 900
    expected = 0.5 / np.sqrt(len(d) / a_m2)
    rows.append(dict(región=reg, cobertura=cov, estado=est, n=len(d),
                     elegibles_kha=a_m2 / 1e7, nn_mediana_km=np.median(nn) / 1e3,
                     nn_min_m=nn.min(), R=nn.mean() / expected))
nn = pd.DataFrame(rows)
nn.to_csv(SMP / "vecino_mas_cercano.csv", index=False)
nn.sort_values("nn_mediana_km").head(10).round(2)

# %% [markdown]
# ## 3. Qué tienen los puntos con cambio
#
# Año, magnitud, duración y NBR previo de la mayor perturbación, por cobertura. Los años
# 2001-2002 (borde de la serie) van sombreados.

# %%
ch = pts[pts.estado == "cambio"]
fig, axs = plt.subplots(1, 4, figsize=(16, 3.8))
yrs = np.arange(2001, 2027)
for cov, c in [("bosque nativo", COVER_COLORS[1]), ("matorral", COVER_COLORS[3])]:
    d = ch[ch.cobertura_2000 == cov]
    axs[0].hist(d.yod, bins=np.arange(2000.5, 2027.5), alpha=0.6, color=c, label=cov)
    axs[1].hist(d.mag / 1000, bins=30, alpha=0.6, color=c)
    axs[2].hist(d.dur, bins=np.arange(0.5, 5.5), alpha=0.6, color=c, rwidth=0.8)
    axs[3].hist(d.preval / 1000, bins=30, alpha=0.6, color=c)
axs[0].axvspan(EDGE_YEARS[0] - 0.5, EDGE_YEARS[1] + 0.5, color="0.85", zorder=-1)
for ax, t in zip(axs, ["año (yod)", "magnitud (ΔNBR)", "duración (años)", "NBR previo"]):
    ax.set_title(t)
axs[0].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(FIGS / "atributos_cambio.png", dpi=200)

# %% [markdown]
# Mediana de magnitud y año por región: dónde están los cambios más intensos y cuándo.

# %%
summ = (ch.groupby(["reg", "cobertura_2000"], observed=True)
        .agg(n=("id", "size"), yod_mediano=("yod", "median"), mag_mediana=("mag", "median"),
             preval_mediano=("preval", "median"), pct_borde_serie=("borde_serie", "mean"))
        .unstack())
summ.loc[:, "pct_borde_serie"] *= 100
summ.round(0)

# %%
fig, ax = plt.subplots(figsize=(11, 4))
order = list(SHORT.values())
for k, cov in enumerate(["bosque nativo", "matorral"]):
    d = [ch[(ch.reg == r) & (ch.cobertura_2000 == cov)].mag / 1000 for r in order]
    bp = ax.boxplot(d, positions=np.arange(len(order)) + (k - 0.5) * 0.35, widths=0.3,
                    patch_artist=True, showfliers=False)
    for b in bp["boxes"]:
        b.set_facecolor(COVER_COLORS[1 if k == 0 else 3]); b.set_alpha(0.7)
ax.set_xticks(range(len(order)), order, rotation=30)
ax.set_ylabel("magnitud (ΔNBR)"); ax.set_title("Magnitud de la perturbación por región (verde oscuro: bosque nativo; claro: matorral)")
plt.tight_layout(); plt.savefig(FIGS / "magnitud_region.png", dpi=200)

# %% [markdown]
# ### En qué terminaron
#
# Cobertura MapBiomas dos años después de la perturbación (solo `yod <= 2020`).

# %%
post = (ch.dropna(subset=["cobertura_posterior"])
        .assign(post=lambda d: d.cobertura_posterior.astype(int).map(dict(enumerate(COVER)))))
ct = pd.crosstab(post.cobertura_2000, post.post, normalize="index") * 100
ct.round(1)

# %% [markdown]
# ## 4. Puntos sin cambio: ¿son estables de verdad?
#
# Un píxel "sin cambio" no tiene perturbaciones abruptas, pero puede tener declinaciones
# lentas o recuperación. Las pendientes de sus segmentos (del VRT de 36 bandas) lo
# muestran. También se compara su NBR con el de los puntos con cambio.

# %%
VRT = LT / "LT_Chile.vrt"
coords = list(zip(pts.geometry.x, pts.geometry.y))
with rasterio.open(VRT) as src:
    seg = np.array(list(src.sample(coords))).astype(float)
    names = list(src.descriptions)
seg[seg == NODATA] = np.nan
S = {n: seg[:, k] for k, n in enumerate(names)}


def trajectory(k):
    """Vértices (años, NBR) del ajuste LandTrendr del punto k."""
    xs, ys = [], []
    for s in range(1, N_SEG + 1):
        y0 = S[f"yod_s{s}"][k]
        if not y0 or np.isnan(y0):
            break
        pre, mag, end = S[f"preval_s{s}"][k], S[f"mag_s{s}"][k], S[f"end_s{s}"][k]
        if not xs:
            xs.append(y0 - 1); ys.append(pre / 1000)
        xs.append(end); ys.append((pre - mag) / 1000)
    return np.array(xs), np.array(ys)


# cambio total de NBR en la serie y mayor declinación lenta (> 4 años)
traj = [trajectory(k) for k in range(len(pts))]
pts["nbr_inicio"] = [y[0] if len(y) else np.nan for _, y in traj]
pts["nbr_fin"] = [y[-1] if len(y) else np.nan for _, y in traj]
slow = np.zeros(len(pts))
for s in range(1, N_SEG + 1):
    m, d = S[f"mag_s{s}"], S[f"dur_s{s}"]
    slow = np.fmax(slow, np.where(d > 4, m, 0))
pts["declinacion_lenta"] = slow / 1000

fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for est, c in STATUS_COLORS.items():
    d = pts[pts.estado == est]
    axs[0].hist(d.nbr_fin - d.nbr_inicio, bins=40, range=(-0.8, 0.8), alpha=0.6, color=c, label=est)
    axs[1].hist(d.declinacion_lenta, bins=30, range=(0, 0.6), alpha=0.6, color=c)
axs[0].set_title("NBR final - inicial del ajuste"); axs[0].legend(frameon=False)
axs[1].set_title("mayor declinación lenta (ΔNBR, segmentos > 4 años)")
plt.tight_layout(); plt.savefig(FIGS / "estabilidad_sin_cambio.png", dpi=200)
nc = pts[pts.estado == "sin cambio"]
print(f"sin cambio con declinación lenta >= 0.10: {100 * (nc.declinacion_lenta >= 0.1).mean():.1f} %")

# %% [markdown]
# ## 5. Trayectorias
#
# Ajuste LandTrendr (NBR) de 6 puntos al azar por estrato y cobertura, todas las regiones
# juntas. La línea vertical marca `yod`.

# %%
rng = np.random.default_rng(0)
fig, axs = plt.subplots(2, 2, figsize=(13, 7), sharex=True, sharey=True)
for ax, ((cov, est), d) in zip(axs.ravel(), pts.groupby(["cobertura_2000", "estado"])):
    for k in rng.choice(d.index, 6, replace=False):
        x, y = traj[k]
        l, = ax.plot(x, y, "o-", ms=3, lw=1, label=f"{pts.reg[k]} #{pts.id[k]}")
        if est == "cambio":
            ax.axvline(pts.yod[k], color=l.get_color(), ls=":", lw=0.8)
    ax.set_title(f"{cov} / {est}"); ax.legend(fontsize=6, frameon=False)
for ax in axs[:, 0]:
    ax.set_ylabel("NBR ajustado")
plt.tight_layout(); plt.savefig(FIGS / "trayectorias.png", dpi=200)

# %% [markdown]
# ## 6. Contexto de cada punto (chips de 30 m)
#
# Ventana de 2.4 km alrededor de 4 puntos con cambio al azar: cobertura 2000, año y
# magnitud de la mayor perturbación. La cruz es el punto.

# %%
from matplotlib.colors import ListedColormap

HALF = 40                                   # 40 px = 1.2 km a cada lado
cmap_cov = ListedColormap(COVER_COLORS)
sel = ch.sample(4, random_state=1)
fig, axs = plt.subplots(len(sel), 3, figsize=(10, 3.2 * len(sel)))
layers = [("mascaras/cobertura_2000.tif", "cobertura 2000", dict(cmap=cmap_cov, vmin=-0.5, vmax=8.5)),
          ("capas/yod.tif", "yod", dict(cmap="viridis", vmin=2001, vmax=2026)),
          ("capas/mag.tif", "mag (ΔNBR x 1000)", dict(cmap="magma_r", vmin=100, vmax=800))]
for row, (_, p) in zip(axs, sel.iterrows()):
    for ax, (f, title, kw) in zip(row, layers):
        with rasterio.open(PROD / f) as src:
            r, c = src.index(p.geometry.x, p.geometry.y)
            a = src.read(1, window=Window(c - HALF, r - HALF, 2 * HALF + 1, 2 * HALF + 1),
                         boundless=True, fill_value=src.nodata)
            a = np.ma.masked_equal(a, src.nodata)
        ax.imshow(a, interpolation="nearest", **kw)
        ax.plot(HALF, HALF, "+", color="cyan", ms=14, mew=2)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"#{p.id} {p.reg} · {title}" if title == "cobertura 2000" else title, fontsize=9)
plt.tight_layout(); plt.savefig(FIGS / "chips.png", dpi=150)

# %% [markdown]
# ## 7. Superficie estimada con los pesos
#
# Con `peso_ha`, la suma por estrato reproduce la superficie elegible. Sirve de plantilla
# para estimar superficie de cambio real cuando los puntos tengan una etiqueta de
# referencia (fotointerpretación): superficie = suma de `peso_ha` de los puntos con
# cambio confirmado.

# %%
est_area = pts.groupby(["reg", "cobertura_2000", "estado"], observed=True).peso_ha.sum().unstack([1, 2]) / 1e3
est_area.loc["Total"] = est_area.sum()
est_area.round(1)

# %% [markdown]
# ## 8. Exportar para revisión visual
#
# KML para Google Earth (una carpeta por estrato) con los atributos clave en cada punto, y
# un CSV con columnas vacías para la fotointerpretación.

# %%
kml_cols = ["id", "reg", "cobertura_2000", "estado", "yod", "mag", "dur", "preval",
            "n_eventos", "borde_serie"]
out = pts.to_crs("EPSG:4326")[kml_cols + ["geometry"]].copy()
out["reg"] = out.reg.astype(str)
out["Name"] = out.id.astype(str)
out["Description"] = out.apply(
    lambda r: f"{r.reg} · {r.cobertura_2000} · {r.estado}"
              + (f" · yod {int(r.yod)} · mag {int(r.mag)}" if r.estado == "cambio" else ""), axis=1)
try:
    out[["Name", "Description", *kml_cols, "geometry"]].to_file(SMP / "puntos_muestreo.kml",
                                                               driver="KML")
    print("KML:", SMP / "puntos_muestreo.kml")
except Exception as e:  # el driver KML depende de la instalación de GDAL
    print("sin KML:", e)

ref = pts.drop(columns="geometry").assign(
    ref_cambio="", ref_anio="", ref_causa="", ref_notas="")
ref[["id", "reg", "cobertura_2000", "estado", "lon", "lat", "yod", "mag", "peso_ha",
     "ref_cambio", "ref_anio", "ref_causa", "ref_notas"]].to_csv(
    SMP / "puntos_para_fotointerpretacion.csv", index=False)
pts.drop(columns="geometry").to_csv(SMP / "puntos_con_trayectoria.csv", index=False)
print(sorted(p.name for p in SMP.iterdir()))

# %% [markdown]
# ## Archivos producidos
#
# | archivo | contenido |
# |---|---|
# | `muestreo/figs/*.png` | figuras de este notebook |
# | `muestreo/vecino_mas_cercano.csv` | distancia al vecino más cercano por estrato |
# | `muestreo/puntos_muestreo.kml` | puntos para Google Earth |
# | `muestreo/puntos_para_fotointerpretacion.csv` | plantilla con columnas `ref_*` vacías |
# | `muestreo/puntos_con_trayectoria.csv` | puntos + NBR inicial/final y declinación lenta |
