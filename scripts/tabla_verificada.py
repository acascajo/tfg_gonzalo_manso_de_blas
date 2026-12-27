"""Ataque a t10 con la evasión verificada, y la defensa comparada semilla a semilla con 'sin defensa'."""
import argparse

import numpy as np

from scripts.tablas import SEMILLAS, carpetas, leer, md

ap = argparse.ArgumentParser()
ap.add_argument("--prefijo", default="greedy_t10")
CARPETAS = carpetas(ap.parse_args().prefijo)


def banco(carpeta):
    """[semillas, presupuestos]: % de blanqueo que sigue detectando
    el banco, con la evasión verificada (vecinos al azar)."""
    filas = []
    for s in SEMILLAS:
        r = leer(carpeta, s, "resumen.json")
        v = leer(carpeta, s, "verificacion.json")
        filas.append([r["recall_sin_ataque"] * (1 - p["evasion_verificada"]) for p in v["curva_verificada"]])
    return np.array(filas) * 100


v0 = leer(CARPETAS["sin defensa"], 0, "verificacion.json")
pres = [p["presupuesto"] for p in v0["curva_verificada"]]
datos = {n: banco(c) for n, c in CARPETAS.items()}
nombres = list(CARPETAS)

print("\nEl banco detecta (verificado), % del blanqueo de test")
print("presup. | " + " | ".join(f"{n:>13}" for n in nombres))
for i, p in enumerate(pres):
    print(f"{p * 100:5.0f} % | " + " | ".join(md(datos[n][:, i]) for n in nombres))

print("\nDiferencia con 'sin defensa', semilla a semilla (puntos)")
print("presup. | " + " | ".join(f"{n:>17}" for n in nombres[1:]))
for i, p in enumerate(pres):
    celdas = []
    for n in nombres[1:]:
        d = datos[n][:, i] - datos["sin defensa"][:, i]
        celdas.append(f"{md(d, '+')} ({int((d > 0).sum())}/5)")
    print(f"{p * 100:5.0f} % | " + " | ".join(celdas))
