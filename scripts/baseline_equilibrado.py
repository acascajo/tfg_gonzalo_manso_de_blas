import argparse
import json
from pathlib import Path
 
import numpy as np
import torch
import yaml
 
from src.eval.metrics import evaluar, umbral_optimo_f1
from src.models.baseline import col_to_index, entrenar_xgboost, puntuacion
from src.models.tabular import cargar_features
 
ROOT = Path(__file__).resolve().parents[1]
VARIANTES = {"e2_sin_peso": None, "e2_sub_1a100": 100, "e2_sub_1a10": 10, "e2_sub_1a1": 1}
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="el YAML del baseline (grafo, semillas, xgb, experimentos)")
    ap.add_argument("--salida", default="results/baseline/full_equilibrado")
    args = ap.parse_args()
 
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    salida = ROOT / args.salida
    salida.mkdir(parents=True, exist_ok=True)
 
    grafo = torch.load(ROOT / cfg["grafo"], weights_only=False)
    X, y, split, nombres = cargar_features(grafo["data"], grafo["meta"]["features_arista"])
    columnas = cfg["experimentos"]["e2_importe_cuentas"]
    X = X[:, col_to_index(nombres, columnas)]                       # [E, 9]
 
    tr = np.flatnonzero(split == 0)
    va, te = split == 1, split == 2
    ilicitas, licitas = tr[y[tr] == 1], tr[y[tr] == 0]
    print(f"train: {len(ilicitas)} ilícitas y {len(licitas)} lícitas | val {int(va.sum())} | test {int(te.sum())}\n")
 
    for nombre, ratio in VARIANTES.items():
        for semilla in cfg["semillas"]:
            rng = np.random.default_rng(semilla)
            if ratio is None:
                idx = tr
            else:
                n = min(ratio * len(ilicitas), len(licitas))
                idx = np.sort(np.concatenate([ilicitas, rng.choice(licitas, n, replace=False)]))
 
            modelo, t_ent = entrenar_xgboost(X[idx], y[idx], X[va], y[va], cfg["xgb"], 1.0, semilla)
            p_va, _ = puntuacion(modelo, X[va])
            p_te, _ = puntuacion(modelo, X[te])
            res = evaluar(y[te], p_te, umbral_optimo_f1(y[va], p_va))
            res.update({
                "experimento": nombre, "semilla": semilla, "licitas_por_ilicita": ratio,
                "n_train": int(len(idx)), "peso": 1.0, "columnas": columnas,
                "best_iteration": int(modelo.best_iteration), "t_entrenar": t_ent,
                "params": cfg["xgb"], "grafo": cfg["grafo"],
            })
            with open(salida / f"{nombre}_semilla{semilla}.json", "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, ensure_ascii=False)
            print(f"{nombre:13s} semilla {semilla} | train {len(idx):>9} | F1 {res['f1']:.3f} | "
                  f"AUC-PR {res['auc_pr']:.4f} | recall@1% {res['recall_fpr1']:.3f} | "
                  f"árboles {modelo.best_iteration} | {t_ent:.1f} s")
        print()
 
 
if __name__ == "__main__":
    main()