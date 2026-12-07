"""¿El modelo detecta blanqueo o recuerda cuentas que ya blanquearon en train?

Parte test en dos grupos:
    cuenta conocida  el origen o el destino aparece en alguna transacción ilícita de train
    cuentas nuevas   ni el origen ni el destino aparecen en ninguna

y compara en cada grupo:
    AUC-PR       depende de la proporción de blanqueo del grupo: solo compara modelos DENTRO de un grupo
    ROC-AUC y recall al 1 % y al 0,1 % FPR   no dependen de esa proporción: sirven para comparar los
                 dos grupos (ROC-AUC solo para eso: como métrica principal se descartó por el desbalance)
    exhaustividad y % de falsas alarmas (falsas / legales) con el umbral elegido en validación

Uso:
    python -m scripts.cuentas_conocidas

Escribe results/cuentas_conocidas.md.
"""
from pathlib import Path

import numpy as np
import torch
import json
from sklearn.metrics import average_precision_score, roc_auc_score

from src.eval.metrics import recall_a_fpr

ROOT = Path(__file__).resolve().parents[1]
GRAFO = "data/processed/amlworld_full.pt"

# Modelo -> (carpeta, nombre de cada semilla)
MODELOS = {
    "XGBoost (e2, sin peso)": ("results/baseline/full_sinpeso", "e2_importe_cuentas_semilla{}"),
    "GNN (sin peso)": ("results/gnn/full_sinpeso", "gnn_s{}"),
}
SEMILLAS = [0, 1, 2, 3, 4]
# (clave, decimales) de cada columna de la segunda tabla
COLUMNAS = [("auc_pr", 4), ("auc_roc", 4), ("recall_fpr1", 3), ("recall_fpr01", 3),
            ("recall", 3), ("fpr_umbral", 3), ("detectadas", 1)]


def grupos_de_test(data):
    """Etiquetas de test y si cada transacción toca una cuenta marcada en train."""
    origen, destino = data.edge_index.numpy()
    split, y = data.edge_split.numpy(), data.edge_label.numpy()

    ilicitas_train = (split == 0) & (y == 1)
    marcadas = np.union1d(origen[ilicitas_train], destino[ilicitas_train])

    test = split == 2
    conocida = np.isin(origen[test], marcadas) | np.isin(destino[test], marcadas)
    return y[test], conocida, len(marcadas)


def medir(y, p, umbral):
    alerta = p >= umbral
    detectadas = int((alerta & (y == 1)).sum())
    return {"recall_fpr01": recall_a_fpr(y, p, 0.001), "fpr_umbral": 100 * alerta[y == 0].mean(),
            "auc_pr": average_precision_score(y, p), "auc_roc": roc_auc_score(y, p),
            "recall_fpr1": recall_a_fpr(y, p, 0.01), "recall": detectadas / y.sum(), "detectadas": detectadas}


def es(media, sd, dec=3):
    return f"{media:.{dec}f} ± {sd:.{dec}f}".replace(".", ",")


def main():
    data = torch.load(ROOT / GRAFO, weights_only=False)["data"]
    y, conocida, n_marcadas = grupos_de_test(data)
    grupos = {"Cuenta conocida": conocida, "Cuentas nuevas": ~conocida, "Todo test": np.ones_like(conocida)}

    lineas = [f"Cuentas marcadas (tocan alguna ilícita de train): {n_marcadas}", "",
              "| Grupo | Transacciones | Positivos | Negativos | % del blanqueo de test |",
              "|---|---|---|---|---|"]
    for nombre, m in grupos.items():
        pos = int(y[m].sum())
        lineas.append(f"| {nombre} | {m.sum():,} | {pos:,} | {int(m.sum()) - pos:,} | "
                      f"{100 * pos / y.sum():.1f} % |".replace(",", "."))

    lineas += ["", "| Modelo | Grupo | AUC-PR | ROC-AUC | Recall al 1 % FPR | Recall al 0,1 % FPR "
               "| Exhaustividad (umbral de val) | % falsas alarmas (umbral de val) | Detectadas |",
               "|---|---|---|---|---|---|---|---|---|"]
    for modelo, (carpeta, nombre) in MODELOS.items():
        resultados = {g: [] for g in grupos}
        for s in SEMILLAS:
            base = ROOT / carpeta / nombre.format(s)
            p = np.load(f"{base}.npz")["p_test"]
            with open(f"{base}.json", encoding="utf-8") as f:
                umbral = json.load(f)["umbral"]
            for g, m in grupos.items():
                resultados[g].append(medir(y[m], p[m], umbral))

        for g, filas in resultados.items():
            celdas = [es(np.mean(v), np.std(v, ddof=1), dec) for clave, dec in COLUMNAS
                      for v in [[r[clave] for r in filas]]]
            lineas.append(f"| {modelo} | {g} | " + " | ".join(celdas) + " |")

    texto = "\n".join(lineas)
    print(texto)
    (ROOT / "results" / "cuentas_conocidas.md").write_text(
        texto + "\n\nMedia ± desviación muestral (n − 1) de 5 semillas. Test del grafo completo.\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
