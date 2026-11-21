"""Las piezas compartidas de la inferencia por bloques espaciales.

Por que existe este modulo
--------------------------
`scripts/118_significancia_margen.py` fijo el idioma de significancia del proyecto: la
afirmacion que el paper hace no es "R2 > 0" sino "este modelo le gana a un modelo nulo
nombrado", que es una comparacion PAREADA de errores de prediccion, y el bootstrap remuestrea
los MISMOS bloques de 20 km que definen la validacion cruzada en vez de remuestrear parcelas.
Cuando ese idioma se necesito otra vez --- con el centrado por celda en lugar del centrado por
banda de latitud --- se copio, y quedaron dos copias de la maquinaria sobre la que se apoyan
todos los asteriscos del manuscrito.

El precedente de que eso termina mal esta escrito en `facetas_paper.py`: la lista de facetas
"estaba duplicada en `scripts/115`, `117`, `120` y `124`, que es exactamente por que sacar dos
facetas tocaba cuatro archivos y se podian desincronizar".

Lo que vive aqui es lo que NO depende de la pregunta: la correccion por multiplicidad, la
semilla por prueba, el centrado por grupo y el bootstrap pareado sobre sumas por bloque. Lo que
NO vive aqui es la REDUCCION que produce esas sumas, porque ahi esta la pregunta: `118` centra
por banda de latitud y promedia entre semillas leyendo un CSV de OOF; `172` centra por celda de
la rejilla y promedia entre draws sobre arreglos en memoria. Esa diferencia es el punto de cada
script y tiene que poder divergir.

Equivalencia medida, no supuesta
--------------------------------
Antes de mover nada se comprobo sobre los datos del proyecto:

    `bh`                          identico al de `scripts/118`, byte a byte
    `semilla_prueba(a, b, c)`     mismo flujo de numeros que `118.semilla_prueba`
    `semilla_prueba(faceta, draw)` mismo flujo que `155.semilla`

Asi que adoptar estas versiones no mueve ningun p ni ningun asterisco. `scripts/118` conserva
por ahora sus propias copias: cambiarlo exige rehacer `significancia_margen.csv` y comprobar
que sale igual, y eso es una tarea con su propia verificacion.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def importar_script(nombre: str, ruta: Path):
    """Carga un script de `scripts/` como modulo, registrandolo en `sys.modules`.

    El registro no es cosmetico. `module_from_spec` + `exec_module` sin registrar NO produce un
    singleton: si un script carga `170` y tambien carga `172` --- que a su vez carga `170` ---,
    el cuerpo de `170` se ejecuta dos veces y quedan dos objetos de modulo distintos con
    constantes separadas. Mientras `MIN_CELDA` valga 3 en las dos copias no se nota; el dia que
    se cambie en un sitio, una mascara se construye con un valor y se reporta con otro, sin
    error. Registrar antes de ejecutar colapsa las dos copias en una.
    """
    if nombre in sys.modules:
        return sys.modules[nombre]
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = mod
    spec.loader.exec_module(mod)
    return mod


def bh(p: np.ndarray) -> np.ndarray:
    """q-valores de Benjamini-Hochberg, con la imposicion de monotonia habitual.

    BH y no Bonferroni porque las facetas estan fuertemente correlacionadas entre si --- varias
    son transformaciones de la misma matriz de comunidad --- y controlar la tasa de error por
    familia seria absurdamente conservador.
    """
    n = len(p)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1.0)
    return out


def semilla_prueba(*partes: object) -> np.random.Generator:
    """Un generador por PRUEBA, derivado de su identidad y no del orden de la corrida.

    Con un solo `default_rng(0)` hilado por todas las pruebas, el sorteo de cada una depende de
    cuantas corrieron antes: cambiar la lista de facetas mueve los $p$ de todas las siguientes
    sin tocar un solo estimador. Se vio al pasar de 20 facetas a 16 --- los margenes quedaron
    identicos al ultimo decimal y aun asi se movieron asteriscos. Con la semilla derivada de la
    identidad de la prueba, agregar o sacar una faceta no toca a las demas.

    La forma variadica subsume las dos que habia: con tres cadenas reproduce el flujo de
    `118.semilla_prueba(familia, modelo, faceta)`, y con `(faceta, draw)` el de `155.semilla`.
    Las dos equivalencias estan comprobadas sobre los datos del proyecto.
    """
    clave = "|".join(str(p) for p in partes)
    h = hashlib.blake2b(clave.encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "big"))


def centrar(v: np.ndarray, inv: np.ndarray) -> np.ndarray:
    """Resta a cada valor la media de su grupo.

    `inv` son indices de grupo contiguos, tal como los devuelve
    `np.unique(claves, return_inverse=True)`. El numero de grupos NO es un parametro: sale de
    `inv`, y pedirlo aparte solo creaba la ocasion de pasar el de otro estrato, que corromperia
    el centrado en silencio en vez de fallar.

    Centrar DOS series por el mismo grupo quita de las dos cualquier nivel comun, asi que lo
    que queda es el orden interno. Es el instrumento que convierte un R2 global en un R2 dentro
    de vecindario.
    """
    cuenta = np.bincount(inv)
    media = np.bincount(inv, weights=v) / cuenta
    return v - media[inv]


def reindexar(claves: np.ndarray) -> np.ndarray:
    """Indices de grupo contiguos a partir de claves arbitrarias.

    Tras filtrar parcelas, los indices viejos siguen apuntando a grupos que quedaron vacios, y
    un grupo vacio da 0/0 en el `bincount` de `centrar`. Reindexar lo evita.
    """
    return np.unique(claves, return_inverse=True)[1]


def sumas_por_bloque(e2: np.ndarray, oc2: np.ndarray, bloque: np.ndarray) -> pd.DataFrame:
    """Suma de error cuadratico y de varianza observada dentro de cada bloque.

    El bootstrap remuestrea bloques, y como todo son sumas sobre parcelas basta precalcular la
    suma por bloque: cada replica es entonces una suma de bloques.
    """
    return (pd.DataFrame({"bloque": bloque, "e2": e2, "oc2": oc2})
            .groupby("bloque", as_index=False)[["e2", "oc2"]].sum())


def bootstrap_pareado(sin: pd.DataFrame, con: pd.DataFrame, n_boot: int,
                      rng: np.random.Generator) -> dict:
    """Bootstrap por bloques de la diferencia de R2 entre dos modelos anidados.

    Las dos entradas son sumas por bloque de `(e2, oc2)`. El estimando es exactamente la
    diferencia de R2, porque el denominador es el mismo en los dos:

        delta = [ sum_i e2_sin,i - sum_i e2_con,i ] / sum_i oc_i^2

    Se remuestrean BLOQUES y no parcelas: remuestrear parcelas trataria vecinas de un mismo
    bosque como independientes y daria intervalos demasiado angostos. El $n$ efectivo de este
    diseno es el numero de bloques espaciales.

    El centrado NO es un parametro de esta funcion, y eso es deliberado: llega hecho dentro de
    `e2` y `oc2`, asi que la misma funcion sirve para el centrado por banda de latitud y para el
    centrado por celda sin saber cual se uso.

    Lo que el bootstrap no cubre: mantiene fijas las predicciones fuera de fold, asi que mide
    incertidumbre sobre la MUESTRA de parcelas, no sobre la particion de la validacion cruzada
    ni sobre la semilla del bosque. Y centra una sola vez sobre la muestra completa: las medias
    por grupo se tratan como conocidas.
    """
    j = sin.merge(con, on="bloque", suffixes=("_s", "_c"))
    assert np.allclose(j.oc2_s, j.oc2_c), (
        "los dos modelos no comparten la varianza observada por bloque, asi que su resta no es "
        "una diferencia de R2 sino una diferencia entre dos muestras")
    es, ec, o2 = j.e2_s.to_numpy(), j.e2_c.to_numpy(), j.oc2_s.to_numpy()
    nb = len(j)
    idx = rng.integers(0, nb, size=(n_boot, nb))
    ss, sc, so = es[idx].sum(1), ec[idx].sum(1), o2[idx].sum(1)
    delta_b = (ss - sc) / so
    return dict(R2_con=float(1 - ec.sum() / o2.sum()),
                R2_sin=float(1 - es.sum() / o2.sum()),
                delta=float((es.sum() - ec.sum()) / o2.sum()),
                p_delta=float((delta_b <= 0).mean()),
                delta_lo=float(np.percentile(delta_b, 2.5)),
                delta_hi=float(np.percentile(delta_b, 97.5)),
                n_bloques=nb)
