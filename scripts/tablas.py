"""Lo que comparten los scripts de tablas: carpetas del ataque, lectura y media +- desviación.

Por defecto, las carpetas del ataque a t10. Para otro modelo se pasa el prefijo al script de la tabla:
    python -m scripts.tabla_ataque --prefijo greedy_sin_bucles
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEMILLAS = range(5)


def carpetas(prefijo="greedy_t10"):
    return {
        "sin defensa": f"results/ataque/{prefijo}",
        "c = 0,1": f"results/ataque/{prefijo}_c0.1",
        "c = 0,5": f"results/ataque/{prefijo}_c0.5",
        "c = 1": f"results/ataque/{prefijo}_c1",
    }


def leer(carpeta, s, fichero):
    with open(ROOT / carpeta / f"s{s}" / fichero, encoding="utf-8") as f:
        return json.load(f)


def md(v, signo=""):
    v = np.asarray(v, dtype=float)
    return f"{v.mean():{signo}5.1f} ± {v.std(ddof=1):4.1f}"
