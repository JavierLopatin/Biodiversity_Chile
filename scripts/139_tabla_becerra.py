#!/usr/bin/env python3
"""La tabla S3: que sostenia la aparente predictibilidad de la riqueza estandarizada.

`scripts/106` mide lo mismo con y sin las 60 parcelas de censo de flora completa, en el pool
con hierbas y en el lenoso. Esta tabla lo deja en LaTeX listo para \\input, con la misma
convencion que `scripts/124`: el archivo trae el entorno `table` entero, caption y label
incluidos, para que el .tex del suplemento no repita nada.

Uso:
    python scripts/139_tabla_becerra.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"

SPECS = [("area_sola", "Plot area alone"),
         ("piso_topo_area", "Topography and plot area"),
         ("clima", "Climate"),
         ("gm", "Reflectance (geometric median)"),
         ("curva", "Phenological curve"),
         ("lsp", "Land-surface phenology"),
         ("gm_clima", "Reflectance and climate")]
TARGETS = [("td_inext_q0", r"TD $q_0$ (coverage-standardised)"),
           ("pd_inext_q0", r"PD $q_0$ (coverage-standardised)"),
           ("lcbd_count_sorensen", r"LCBD S{\o}rensen")]


def num(v: float) -> str:
    return "---" if pd.isna(v) else f"${v:+.3f}$"


def main() -> None:
    d = pd.read_csv(TAB / "control_becerra.csv").set_index(["variante", "spec", "target"])
    out = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
           r"\caption{Out-of-fold $R^2$ with and without the 60 complete-flora plots, in the "
           r"pool that includes herbaceous records and in the woody pool used throughout the "
           r"paper. Spatial block cross-validation at 20\,km; $\Delta$ is the change on "
           r"removing those plots. The woody filter leaves 50 of them in the two richness "
           r"pools, because the five-species floor of the coverage estimators excludes the "
           r"rest; all 60 remain in the LCBD pool.}",
           r"\label{tab:s_becerra}",
           r"\begin{tabular}{lrrrrrr}", r"\toprule",
           r"& \multicolumn{3}{c}{With herbaceous records} & \multicolumn{3}{c}{Woody pool} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           r"Design & All & Without & $\Delta$ & All & Without & $\Delta$ \\",
           r"\midrule"]
    primero = True
    for tgt, lab_t in TARGETS:
        if not primero:
            out.append(r"\addlinespace")
        primero = False
        out.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{lab_t}}}}} \\\\")
        for spec, lab_s in SPECS:
            fila = [lab_s]
            for var in ("con_hierbas", "lenoso"):
                k = (var, spec, tgt)
                r = d.loc[k] if k in d.index else None
                fila += (["---"] * 3 if r is None else
                         [num(r.R2_todas), num(r.R2_sin_becerra), num(r.delta)])
            out.append(" & ".join(fila) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "S3_becerra.tex").write_text("\n".join(out) + "\n")
    print(f"-> {TAB / 'S3_becerra.tex'}")


if __name__ == "__main__":
    main()
