"""Acciones del atacante en los casos que se esconden (subgrafo fijo), por escenario."""
import argparse
from collections import Counter

import numpy as np

from scripts.tablas import SEMILLAS, carpetas, leer, md

ap = argparse.ArgumentParser()
ap.add_argument("--prefijo", default="greedy_t10")
CARPETAS = carpetas(ap.parse_args().prefijo)

for nombre, carpeta in CARPETAS.items():
    tipos = Counter()
    n_pasos, n_casos = 0, 0
    con_mula, costes = [], []
    for s in SEMILLAS:
        cs = [c for c in leer(carpeta, s, "casos.json") if c["detectada_en_subgrafo_fijo"] and c["exito"]]
        for c in cs:
            costes.append(c["coste_total"])
            for p in c["pasos"]:
                tipos[f"{p['tipo']} {p['importe_frac']:g}"] += 1
        n_pasos += sum(len(c["pasos"]) for c in cs)
        n_casos += len(cs)
        con_mula.append(100 * np.mean([any(p["mula_nueva"] for p in c["pasos"]) for c in cs]))
    print(f"\n== {nombre}: {n_casos} éxitos, "
          f"{n_pasos / n_casos:.1f} pasos/caso, "
          f"coste mediano {np.median(costes):.3f}")
    print(f"   casos con mula: {md(con_mula)} %  {np.round(con_mula, 1)}")
    for k, v in sorted(tipos.items()):
        print(f"   {k:<28} {100 * v / n_pasos:5.1f} %")
