"""Las facetas que el paper reporta, su orden y sus rotulos, en un solo lugar.

Esta lista estaba duplicada en `scripts/115`, `117`, `120` y `124`, que es exactamente por que
sacar dos facetas tocaba cuatro archivos y se podian desincronizar. Las figuras y las tablas la
importan de aqui.

QUE ESTA FUERA Y POR QUE
------------------------
`ses_mpd_unified` y `ses_mntd_unified` (decision del 2026-10-01). Un SES estandariza la metrica
contra un nulo de barajado de etiquetas para quitarle la dependencia de la riqueza, y eso sirve
para preguntar por procesos de ensamblaje. Aqui no hay nada que quitar y la pregunta es otra.
Medido sobre el pool lenoso:

    rho(MPD, SES MPD)   = +0,971     rho(MPD, riqueza)  = +0,160
    rho(MNTD, SES MNTD) = +0,874     rho(MNTD, riqueza) = -0,221, y SES MNTD queda en +0,129

O sea MPD casi no depende de la riqueza, asi que su SES es la misma variable; y en MNTD el SES
no quita la dependencia sino que le cambia el signo. Los margenes de cada par son ademas casi
iguales columna por columna: |MPD - SES MPD| <= 0,011 y |MNTD - SES MNTD| <= 0,038. Eran filas
duplicadas.

`ses_pd_unified` SE QUEDA, y no por simetria. La PD de Faith correlaciona +0,843 con la riqueza
-- es casi una medida de riqueza-- y su SES baja a +0,095, con rho 0,560 entre las dos. Ahi el
SES si hace su trabajo, y responde una pregunta que el paper si hace: si la estructura
filogenetica es predecible MAS ALLA de la riqueza.

UNA SOLA ORDENACION, Y UNA SOLA FORMA (decision del 2026-10-13)
--------------------------------------------------------------
El texto principal usa Isomap sobre PRESENCIA/AUSENCIA, ejes 1 a 3. Antes llevaba seis ejes
--p/a y frecuencia-- y ademas convivia con cuatro de PCoA, asi que el lector encontraba cuatro
sistemas de ordenacion repartidos entre texto, tablas y suplemento.

La forma de frecuencia sale por una razon de datos y no de resultados: depende del parametro de
abundancia, y en este pool ese parametro no es uno sino tres --cobertura en 546 parcelas,
conteo en 479 y area basal en 3--. Es la misma heterogeneidad de protocolo que el paper elimina
al definir la especie, reaparecida en la matriz de disimilitud. La forma p/a no depende de el y
ademas cubre mas parcelas (3.094 contra 3.040). La decision se tomo sobre esas cifras, antes de
mirar los margenes de cada forma.

PCoA e Isomap-frecuencia siguen calculandose y viven en el suplemento: el primero sostiene la
eleccion de metodo, el segundo la de forma.

DARK DIVERSITY AL SUPLEMENTO (decision del 2026-10-13)
------------------------------------------------------
No sale por ser dificil de explicar sino porque no es evidencia independiente. `DarkDiv`
hipergeometrico (script 55) la estima DESDE la matriz de co-ocurrencia, asi que es composicion
calculada desde composicion y reportada como un conteo. Se ve en las correlaciones sobre el
pool lenoso (n = 3.094):

    rho(dark, Isomap 1) = +0,675     rho(dark, Isomap 3) = -0,497
    rho(dark, riqueza)  = +0,214

O sea no es una medida de cantidad disfrazada de otra cosa --con la riqueza casi no habla-- sino
un gradiente composicional. Su unica celda significativa es sobre clima (+0,034, q = 0,007);
sobre ubicacion no pasa (+0,013, q = 0,47). Esa celda ya la dicen la ordenacion y LCBD, y es
ademas la unica faceta sin contraparte en la replica global, que no la calcula.

Queda escrito aqui el contraargumento, porque es real: es la unica variable de tipo CANTIDAD
con margen positivo sobre clima, y sacarla del texto principal se puede leer como sacar el caso
incomodo. Por eso va al suplemento con el rho a la vista y no se borra: lo que explica su
margen positivo es su contenido composicional, asi que confirma la tesis en vez de debilitarla.
"""

from __future__ import annotations

#: (nombre de la familia, facetas) en el orden en que el paper las presenta.
FAMILIAS: list[tuple[str, list[str]]] = [
    ("Taxonomic richness", ["hill_q0_unified", "td_inext_q0", "td_inext_q1", "td_inext_q2"]),
    ("Phylogenetic", ["pd_inext_q0", "pd_inext_q1", "pd_inext_q2",
                      "mpd_unified", "mntd_unified", "ses_pd_unified"]),
    ("Compositional uniqueness", ["lcbd_count_sorensen", "lcbd_pa_unified",
                                  "lcbd_freq_unified"]),
    ("Floristic composition (ordination)", ["isomap1_pa_unified", "isomap2_pa_unified",
                                            "isomap3_pa_unified"]),
]
ORDEN: list[str] = [f for _, fs in FAMILIAS for f in fs]

#: La familia de cada faceta. Es la inversion de `FAMILIAS` y escribe la columna `familia` de
#: las tablas del paper; estaba calculada a mano en dos scripts, que es el mismo problema que
#: este modulo existe para resolver.
FAMILIA_DE: dict[str, str] = {f: n for n, fs in FAMILIAS for f in fs}

#: LA ESCALERA ANIDADA de conjuntos de predictores, en orden de inclusion. Cada uno contiene al
#: anterior, asi que la diferencia entre dos aisla el bloque que se agrego y nada mas. Es
#: vocabulario del paper igual que `FAMILIAS`, no detalle de un script: `scripts/170`, `171`,
#: `172` y `173` tienen que estar de acuerdo sobre que contrastes existen, o escriben tablas
#: que no se pueden unir.
ESCALERA: list[str] = ["coords_elev", "coords_elev+amb", "coords_elev+gm",
                       "coords_elev+amb+gm"]

#: (nombre del peldano, conjunto CON el bloque, conjunto SIN el bloque). La distincion que el
#: manuscrito confundia: estas son comparaciones de APORTE, entre conjuntos anidados. Las que
#: el texto reporta hoy son de SUSTITUCION --- `ambiental` no lleva lon/lat --- y una
#: sustitucion no contesta si un bloque aporta.
PELDANOS: list[tuple[str, str, str]] = [
    ("clima sobre ubicacion",        "coords_elev+amb",    "coords_elev"),
    ("sensor sobre ubicacion",       "coords_elev+gm",     "coords_elev"),
    ("sensor sobre ubicacion+clima", "coords_elev+amb+gm", "coords_elev+amb"),
    ("clima dado el sensor",         "coords_elev+amb+gm", "coords_elev+gm"),
]

#: EL PELDANO QUE DECIDE: que anade la reflectancia sobre posicion Y clima. Vive aqui, y no en
#: cada script, porque esta cadena se hashea dentro de la semilla del bootstrap en
#: `scripts/172` (`BQ.semilla_prueba(fac, nombre, esc, radio, estrato)`): reescribirla re-sortea
#: todas las replicas y mueve todos los $p$ sin tocar un estimador. Es vocabulario congelado.
#: Un sitio que se olvide de actualizarla no falla: selecciona un marco vacio y escribe una
#: tabla vacia, que es el modo de fallo mas caro de los dos.
DECIDE: str = PELDANOS[2][0]

#: Fuera del texto principal, con el motivo. No se borran del pipeline: siguen calculandose y
#: siguen en el suplemento, pero no entran en figuras, tablas ni familias de correccion.
EXCLUIDAS = {
    "ses_mpd_unified": "redundante con MPD (rho 0,971); MPD apenas depende de la riqueza",
    "ses_mntd_unified": "redundante con MNTD (rho 0,874); el SES no quita la dependencia",
}

#: Ordenaciones del suplemento: PCoA sostiene la eleccion de metodo y la forma de frecuencia
#: la de forma. Siguen en el pipeline; no entran en figuras, tablas ni familias de correccion.
PCOA = ["pcoa1_pa_unified", "pcoa2_pa_unified", "pcoa1_freq_unified", "pcoa2_freq_unified"]
SUPLEMENTO = {
    "isomap1_freq_unified": "forma de frecuencia: depende del parametro de abundancia",
    "isomap2_freq_unified": "forma de frecuencia: depende del parametro de abundancia",
    "isomap3_freq_unified": "forma de frecuencia: depende del parametro de abundancia",
    "dark_n_unified": "composicion calculada desde composicion (rho 0,675 con Isomap 1)",
}

LAB: dict[str, str] = {
    "hill_q0_unified": r"Richness $q_0$ (raw)",
    "td_inext_q0": r"TD $q_0$ (cov.-std.)", "td_inext_q1": r"TD $q_1$ (cov.-std.)",
    "td_inext_q2": r"TD $q_2$ (cov.-std.)",
    "pd_inext_q0": r"PD $q_0$ (cov.-std.)", "pd_inext_q1": r"PD $q_1$ (cov.-std.)",
    "pd_inext_q2": r"PD $q_2$ (cov.-std.)",
    "mpd_unified": "MPD", "mntd_unified": "MNTD", "ses_pd_unified": "SES PD",
    "ses_mpd_unified": "SES MPD", "ses_mntd_unified": "SES MNTD",
    "lcbd_count_sorensen": "LCBD Sørensen", "lcbd_pa_unified": "LCBD (p/a)",
    "lcbd_freq_unified": "LCBD (freq.)",
    "dark_n_unified": "Dark diversity",
    **{f"{m}{i}_{v}_unified": f"{'Isomap' if m == 'isomap' else 'PCoA'} {i} "
       f"({'p/a' if v == 'pa' else 'freq.'})"
       for m in ("isomap", "pcoa") for i in (1, 2, 3) for v in ("pa", "freq")},
}
