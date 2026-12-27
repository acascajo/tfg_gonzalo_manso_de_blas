"""Tabla final de la comparación: media + - desviación de las 5 semillas, en test.
"""
import csv
import json

import numpy as np

from scripts.tablas import ROOT

ILICITAS_TEST = 1143


MODELOS = {
    "XGBoost (e2, sin peso)": ("results/baseline/full_sinpeso", "e2_importe_cuentas_semilla*.json"),
    "GNN (sin peso)": ("results/gnn/full_sinpeso", "gnn_s*.json"),
    "GNN t10 (con bucles)": ("results/gnn/full_t10", "gnn_s*.json"),
    "GNN sin bucles (final)": ("results/gnn/full_optuna_sin_bucles", "gnn_s*.json"),
}

# (clave, título, decimales, porcentaje)
COLUMNAS = [
    ("auc_pr", "AUC-PR", 4, False),
    ("f1", "F1", 3, False),
    ("precision", "Precisión", 1, True),
    ("exhaustividad", "Exhaustividad", 1, True),
    ("recall_fpr1", "Recall al 1 % FPR", 3, False),
    ("tp", "TP", 1, False),
    ("fp", "FP", 1, False),
]


def leer_semilla(ruta):
    with open(ruta, encoding="utf-8") as f:
        r = json.load(f)
    tp, fp, fn = r["tp"], r["fp"], r["fn"]

    if tp + fn != ILICITAS_TEST:
        raise ValueError(f"{ruta.name}: tp + fn = {tp + fn}, deberían ser {ILICITAS_TEST} ilícitas")

    precision = tp / (tp + fp)
    exhaustividad = tp / (tp + fn)
    f1 = 2 * precision * exhaustividad / (precision + exhaustividad)
    if abs(f1 - r["f1"]) > 1e-6:
        raise ValueError(f"{ruta.name}: el F1 de la matriz ({f1:.6f}) no cuadra con el del JSON ({r['f1']:.6f})")

    return {"auc_pr": r["auc_pr"], "f1": r["f1"], "precision": precision, "exhaustividad": exhaustividad,
            "recall_fpr1": r["recall_fpr1"], "tp": tp, "fp": fp}


def es(x, decimales, porcentaje):
    texto = f"{x * 100 if porcentaje else x:.{decimales}f}".replace(".", ",")
    return texto + " %" if porcentaje else texto


def main():
    filas_md, filas_csv = [], []
    for modelo, (carpeta, patron) in MODELOS.items():
        rutas = sorted((ROOT / carpeta).glob(patron))
        if len(rutas) != 5:
            raise SystemExit(f"{modelo}: hay {len(rutas)} semillas en {carpeta}, se esperaban 5")
        semillas = [leer_semilla(r) for r in rutas]

        fila_md, fila_csv = [modelo], {"modelo": modelo}
        for clave, _, dec, pct in COLUMNAS:
            v = np.array([s[clave] for s in semillas], dtype=float)
            media, sd = v.mean(), v.std(ddof=1)
            fila_md.append(f"{es(media, dec, pct)} ± {es(sd, dec, pct)}")
            fila_csv[f"{clave}_media"], fila_csv[f"{clave}_sd"] = media, sd
        filas_md.append(fila_md)
        filas_csv.append(fila_csv)

    cabecera = ["Modelo"] + [titulo for _, titulo, _, _ in COLUMNAS]
    md = ["| " + " | ".join(cabecera) + " |", "|" + "---|" * len(cabecera)]
    md += ["| " + " | ".join(f) + " |" for f in filas_md]
    texto = "\n".join(md)
    print(texto)

    (ROOT / "results" / "tabla_final.md").write_text(
        texto + "\n\nMedia ± desviación muestral (n − 1) de 5 semillas. Test del grafo completo.\n",
        encoding="utf-8")
    with open(ROOT / "results" / "tabla_final.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=filas_csv[0].keys())
        w.writeheader()
        w.writerows(filas_csv)
    print("\nGuardada en results/tabla_final.md y results/tabla_final.csv")


if __name__ == "__main__":
    main()
