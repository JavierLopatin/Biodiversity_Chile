"""Lector minimo de SVG a trazos de matplotlib, para que los iconos queden VECTORIALES.

Matplotlib no lee SVG. La alternativa habitual --exportar a PNG y pegarlo-- mete un raster en
una figura que por lo demas es vectorial, y en un paper eso se nota al ampliar. Aqui los SVG se
traducen a `matplotlib.path.Path`, asi que salen con resolucion infinita y pesan nada.

ALCANCE DELIBERADAMENTE CHICO. Entiende `rect`, `circle`, `ellipse`, `line`, `polyline`,
`polygon` y `path` con los comandos M, L, H, V, C, Z (absolutos y relativos), mas los atributos
`fill`, `stroke`, `stroke-width`, heredados de `<g>`. No entiende arcos, transformaciones,
gradientes ni mascaras: los iconos de `figures/iconos` estan dibujados dentro de ese subconjunto
a proposito. Si alguien reemplaza un archivo por uno de Illustrator con cosas fuera de alcance,
`leer()` levanta ValueError y quien llama decide que hacer.

Convencion: el SVG declara `viewBox="0 0 W H"` y `dibujar()` lo encaja en una caja respetando el
aspecto. El eje y se invierte, porque en SVG crece hacia abajo.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path as Ruta

import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.path import Path

NS = "{http://www.w3.org/2000/svg}"
_NUM = re.compile(r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?")
#: Un circulo se aproxima con cuatro cubicas; esta es la constante clasica.
K = 4.0 / 3.0 * (np.sqrt(2.0) - 1.0)


def _f(e, k, d=0.0):
    try:
        return float(e.get(k, d))
    except (TypeError, ValueError):
        return d


def _elipse(cx, cy, rx, ry):
    """Elipse como cuatro cubicas de Bezier, la construccion clasica con K = 4/3 (raiz2 - 1)."""
    v = [(cx + rx, cy)]
    for (c1, c2, fin) in (
            ((cx + rx, cy + ry * K), (cx + rx * K, cy + ry), (cx, cy + ry)),
            ((cx - rx * K, cy + ry), (cx - rx, cy + ry * K), (cx - rx, cy)),
            ((cx - rx, cy - ry * K), (cx - rx * K, cy - ry), (cx, cy - ry)),
            ((cx + rx * K, cy - ry), (cx + rx, cy - ry * K), (cx + rx, cy))):
        v += [c1, c2, fin]
    return v, [Path.MOVETO] + [Path.CURVE4] * (len(v) - 1)


def _trazo_path(d: str):
    """M/L/H/V/C/Z, absolutos y relativos. Cualquier otro comando levanta ValueError."""
    v, c = [], []
    pos = np.zeros(2)
    ini = np.zeros(2)
    # La clase incluye TODOS los comandos de SVG, no solo los soportados: si solo listara los
    # soportados, un arco `a` no se reconoceria como comando y se tragaria como argumento del
    # anterior, produciendo un trazo silenciosamente mal formado en vez de un error.
    for cmd, args in re.findall(r"([MmLlHhVvCcSsQqTtAaZz])([^MmLlHhVvCcSsQqTtAaZz]*)", d):
        n = [float(x) for x in _NUM.findall(args)]
        rel = cmd.islower()
        k = cmd.upper()
        if k == "M":
            for i in range(0, len(n), 2):
                p = np.array(n[i:i + 2]) + (pos if rel else 0)
                v.append(tuple(p)); c.append(Path.MOVETO if i == 0 else Path.LINETO)
                pos = p
                if i == 0:
                    ini = p.copy()
        elif k == "L":
            for i in range(0, len(n), 2):
                pos = np.array(n[i:i + 2]) + (pos if rel else 0)
                v.append(tuple(pos)); c.append(Path.LINETO)
        elif k in "HV":
            for x in n:
                pos = pos.copy()
                j = 0 if k == "H" else 1
                pos[j] = x + (pos[j] if rel else 0)
                v.append(tuple(pos)); c.append(Path.LINETO)
        elif k == "C":
            for i in range(0, len(n), 6):
                b = np.array(n[i:i + 6]).reshape(3, 2) + (pos if rel else 0)
                v += [tuple(p) for p in b]; c += [Path.CURVE4] * 3
                pos = b[-1]
        elif k == "Z":
            v.append(tuple(ini)); c.append(Path.CLOSEPOLY)
            pos = ini.copy()
        else:
            raise ValueError(f"comando SVG fuera de alcance: {cmd} (soportados: M L H V C Z)")
    return v, c


def leer(ruta) -> tuple[list[dict], tuple[float, float]]:
    """Devuelve (figuras, (ancho, alto) del viewBox). Cada figura es {vertices, codigos, estilo}."""
    raiz = ET.parse(Ruta(ruta)).getroot()
    vb = [float(x) for x in _NUM.findall(raiz.get("viewBox", "0 0 64 64"))]
    tam = (vb[2], vb[3])
    out = []

    def recorrer(nodo, hered):
        for e in nodo:
            et = e.tag.replace(NS, "")
            est = {**hered, **{k: e.get(k) for k in
                               ("fill", "stroke", "stroke-width") if e.get(k) is not None}}
            if et == "g":
                recorrer(e, est); continue
            if "transform" in e.attrib:
                raise ValueError("transform no esta soportado")
            if et == "rect":
                x, y = _f(e, "x"), _f(e, "y")
                w, h = _f(e, "width"), _f(e, "height")
                v = [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)]
                c = [Path.MOVETO] + [Path.LINETO] * 3 + [Path.CLOSEPOLY]
            elif et in ("circle", "ellipse"):
                r = _f(e, "r")
                v, c = _elipse(_f(e, "cx"), _f(e, "cy"),
                               r or _f(e, "rx"), r or _f(e, "ry"))
            elif et == "line":
                v = [(_f(e, "x1"), _f(e, "y1")), (_f(e, "x2"), _f(e, "y2"))]
                c = [Path.MOVETO, Path.LINETO]
            elif et in ("polyline", "polygon"):
                n = [float(x) for x in _NUM.findall(e.get("points", ""))]
                v = list(zip(n[::2], n[1::2]))
                c = [Path.MOVETO] + [Path.LINETO] * (len(v) - 1)
                if et == "polygon":
                    v.append(v[0]); c.append(Path.CLOSEPOLY)
            elif et == "path":
                v, c = _trazo_path(e.get("d", ""))
            else:
                raise ValueError(f"elemento SVG fuera de alcance: {et}")
            if v:
                out.append({"v": v, "c": c, "e": est})
    recorrer(raiz, {})
    return out, tam


def dibujar(ax, ruta, x, y, alto, zorder=6) -> bool:
    """Encaja el icono en una caja de `alto` unidades de datos centrada en (x, y).

    Devuelve False si el archivo no existe o usa algo fuera de alcance, para que la figura
    pueda salir igual sin el icono en vez de romperse.
    """
    try:
        figuras, (w, h) = leer(ruta)
    except (FileNotFoundError, ET.ParseError, ValueError):
        return False
    s = alto / h
    x0, y0 = x - w * s / 2.0, y - alto / 2.0
    # `stroke-width` viene en unidades del viewBox y matplotlib quiere PUNTOS. Hay que pasar
    # por el transform de los datos: cuantos puntos mide una unidad de dato en este eje. Sin
    # esto los trazos salen del orden de 0,05 pt, o sea invisibles.
    t = ax.transData
    pt_por_dato = abs(t.transform((0, 1))[1] - t.transform((0, 0))[1]) * 72.0 / ax.figure.dpi
    for f in figuras:
        vs = np.asarray(f["v"], float)
        # SVG crece hacia abajo; la figura hacia arriba.
        pts = np.c_[x0 + vs[:, 0] * s, y0 + (h - vs[:, 1]) * s]
        est = f["e"]
        relleno = est.get("fill", "none")
        borde = est.get("stroke", "none")
        ax.add_patch(PathPatch(
            Path(pts, f["c"]),
            fc="none" if relleno in (None, "none") else relleno,
            ec="none" if borde in (None, "none") else borde,
            lw=float(est.get("stroke-width", 1.0)) * s * pt_por_dato,
            joinstyle="round", capstyle="round", zorder=zorder))
    return True
