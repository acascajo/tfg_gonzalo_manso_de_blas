import argparse
import json
from pathlib import Path
 
import numpy as np
import torch
import yaml
 
from src.eval.metrics import evaluar, umbral_optimo_f1
from src.models.baseline import col_to_index, entrenar_xgboost, peso_clase, puntuacion
from src.models.tabular import cargar_features
 
ROOT = Path(__file__).resolve().parents[1]
 
 
def valor_escalado(meta, nombre, valor):
    """Cómo queda `valor` (0 o 1) de la columna `nombre` después de estandarizar."""
    k = meta["features_arista"].index(nombre)
    return float((valor - meta["mu_e"][k]) / meta["std_e"][k])
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="el YAML de los controles (grafo con formato)")
    ap.add_argument("--salida", default="results/baseline/full_formato")
    args = ap.parse_args()
 
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    salida = ROOT / args.salida
    salida.mkdir(parents=True, exist_ok=True)
 
    grafo = torch.load(ROOT / cfg["grafo"], weights_only=False)
    meta = grafo["meta"]
    X, y, split, nombres = cargar_features(grafo["data"], meta["features_arista"])
    columnas = cfg["experimentos"]["e3_formato"]
    X = X[:, col_to_index(nombres, columnas)]
    j_ach, j_wire = columnas.index("formato_ACH"), columnas.index("formato_Wire")
 
    ach_0, ach_1 = valor_escalado(meta, "formato_ACH", 0), valor_escalado(meta, "formato_ACH", 1)
    wire_1 = valor_escalado(meta, "formato_Wire", 1)
 
    tr, va, te = split == 0, split == 1, split == 2
    y_te, X_te = y[te], X[te]
    es_ach = X_te[:, j_ach] > (ach_0 + ach_1) / 2                    # [S_test] ¿era ACH?
    cambian = (y_te == 1) & es_ach                                   # el blanqueo que pasa a Wire
    X_mod = X_te.copy()
    X_mod[cambian, j_ach] = ach_0
    X_mod[cambian, j_wire] = wire_1
    print(f"Blanqueo en test: {int(y_te.sum())}, de él ACH: {int(cambian.sum())} "
          f"({100 * cambian.sum() / y_te.sum():.0f} %). Se cambian a Wire.\n")
 
    peso = float(cfg["peso"]) if "peso" in cfg else peso_clase(y[tr])
    for semilla in cfg["semillas"]:
        modelo, _ = entrenar_xgboost(X[tr], y[tr], X[va], y[va], cfg["xgb"], peso, semilla)
        p_va, _ = puntuacion(modelo, X[va])
        umbral = umbral_optimo_f1(y[va], p_va)
        p_antes, _ = puntuacion(modelo, X_te)
        p_despues, _ = puntuacion(modelo, X_mod)
        antes, despues = evaluar(y_te, p_antes, umbral), evaluar(y_te, p_despues, umbral)
 
        det_antes = int(((p_antes >= umbral) & (y_te == 1)).sum())
        det_despues = int(((p_despues >= umbral) & (y_te == 1)).sum())
        despues.update({
            "experimento": "e3_formato_cambiado", "semilla": semilla,
            "cambiadas_a_wire": int(cambian.sum()),
            "detectadas_antes": det_antes, "detectadas_despues": det_despues,
            "auc_pr_antes": antes["auc_pr"], "f1_antes": antes["f1"],
            "recall_fpr1_antes": antes["recall_fpr1"],
            "best_iteration": int(modelo.best_iteration), "params": cfg["xgb"], "grafo": cfg["grafo"],
        })
        with open(salida / f"e3_formato_cambiado_semilla{semilla}.json", "w", encoding="utf-8") as f:
            json.dump(despues, f, indent=2, ensure_ascii=False)
        print(f"semilla {semilla} | detectadas {det_antes} → {det_despues} | "
              f"AUC-PR {antes['auc_pr']:.4f} → {despues['auc_pr']:.4f} | "
              f"recall@1% {antes['recall_fpr1']:.3f} → {despues['recall_fpr1']:.3f}")
 
 
if __name__ == "__main__":
    main()