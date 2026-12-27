"""Curva del ataque (subgrafo fijo) por escenario: media ± desviación de las 5 semillas."""
import argparse

from scripts.tablas import SEMILLAS, carpetas, leer, md

ap = argparse.ArgumentParser()
ap.add_argument("--prefijo", default="greedy_t10")
CARPETAS = carpetas(ap.parse_args().prefijo)

for nombre, carpeta in CARPETAS.items():
    rs = [leer(carpeta, s, "resumen.json") for s in SEMILLAS]

    for r in rs:
        e = [p["evasion"] for p in r["curva"]]
        assert all(b >= a for a, b in zip(e, e[1:])), f"{nombre}, semilla {r['semilla']}: baja"

    print()
    print(f"== {nombre} | detectadas {[r['detectadas'] for r in rs]} | válidas {[r['validas'] for r in rs]}")
    print(f"   blanqueo detectado sin ataque: {md([100 * r['recall_sin_ataque'] for r in rs])}")
    print("   presupuesto |    evaden     | el banco detecta")
    for i, punto in enumerate(rs[0]["curva"]):
        pres = punto["presupuesto"]
        assert all(r["curva"][i]["presupuesto"] == pres for r in rs)
        ev = md([100 * r["curva"][i]["evasion"] for r in rs])
        rb = md([100 * r["curva"][i]["recall_bajo_ataque"] for r in rs])
        print(f"   {pres * 100:9.0f} % | {ev} | {rb}")
