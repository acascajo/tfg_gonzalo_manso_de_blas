"""Lo que comparten los scripts de tablas: carpetas del ataque, lectura y media +- desviación."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEMILLAS = range(5)
CARPETAS = {
    "sin defensa": "results/ataque/greedy_t10",
    "c = 0,1": "results/ataque/greedy_t10_c0.1",
    "c = 0,5": "results/ataque/greedy_t10_c0.5",
    "c = 1": "results/ataque/greedy_t10_c1",
}


def leer(carpeta, s, fichero):
    with open(ROOT / carpeta / f"s{s}" / fichero, encoding="utf-8") as f:
        return json.load(f)


def md(v, signo=""):
    v = np.asarray(v, dtype=float)
    return f"{v.mean():{signo}5.1f} ± {v.std(ddof=1):4.1f}"
