"""Entrena la GNN con varias semillas y guarda los resultados como el baseline.

Uso:
    python -m scripts.entrenar_gnn --config configs/gnn_dev.yaml
    python -m scripts.entrenar_gnn --config configs/gnn_dev.yaml --semilla 2   # solo esa semilla

Por cada semilla, en la carpeta `salida` del YAML:
    gnn_s{semilla}.json  nota en test, umbral, historial de épocas, tiempos y configuración
    gnn_s{semilla}.npz   p_val, p_test, ids_val, ids_test (mismo orden que los .npz del baseline)
    gnn_s{semilla}.pt    pesos de la mejor época (según la AUC-PR de validación)

Protocolo (igual que XGBoost): se entrena en train; validación decide la mejor
época y el umbral; test solo se mira al final, una vez.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.amlworld import vistas
from src.eval.metrics import evaluar, imprimir_matriz, umbral_optimo_f1
from src.models.gnn import cargadores, construir, entrenar, puntuar
from src.utils.seeds import get_device, set_seed

ROOT = Path(__file__).resolve().parents[1]


def entrenar_una_semilla(cfg, grafo_path, data, vs, semilla, device, salida):
    set_seed(semilla)
    inv = cfg["inversas"]
    va, te = vs["val"], vs["test"]

    loaders = cargadores(vs, cfg["cargador"])
    modelo = construir(data, vs["train"], cfg["modelo"], device)
    n_param = sum(p.numel() for p in modelo.parameters())
    y_te = te["edge_label"].numpy()             # [S_test]
    base = f"gnn_s{semilla}"

    # --- Épocas: entrenar, mirar validación, quedarse con la mejor ---------------
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_inicio = time.perf_counter()
    r = entrenar(modelo, loaders, vs, data, inv, cfg["entrenamiento"], device)
    t_total = time.perf_counter() - t_inicio
    torch.save(r["pesos"], salida / f"{base}.pt")

    # --- Nota final: mejor época, umbral en validación, nota en test -------------
    modelo.load_state_dict(r["pesos"])
    torch.manual_seed(semilla)                  # mismo muestreo al puntuar
    p_va, _ = puntuar(modelo, loaders["val"], va, data, inv, device)
    p_te, t_te = puntuar(modelo, loaders["test"], te, data, inv, device)

    umbral = umbral_optimo_f1(va["edge_label"].numpy(), p_va)
    res = evaluar(y_te, p_te, umbral)
    vram = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    res.update({
        "experimento": "gnn",
        "semilla": semilla,
        "mejor_epoca": r["mejor_epoca"],
        "auc_pr_val_mejor": r["auc_pr_val_mejor"],
        "historial": r["historial"],
        "t_entrenar_total": t_total,
        "t_puntuar_test": t_te,
        "vram_max_mb": vram,
        "n_parametros": n_param,
        "dispositivo": str(device),
        "grafo": str(grafo_path),
        "config": cfg,
    })

    with open(salida / f"{base}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    np.savez(salida / f"{base}.npz", p_val=p_va, p_test=p_te,
             ids_val=va["edge_label_id"].numpy(), ids_test=te["edge_label_id"].numpy())

    print(f"gnn semilla {semilla} | F1 {res['f1']:.3f} | AUC-PR {res['auc_pr']:.4f} | "
          f"recall@1% {res['recall_fpr1']:.3f} | mejor época {r['mejor_epoca']} | {t_total / 60:.1f} min")
    imprimir_matriz(res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--semilla", type=int, help="entrena solo esta semilla (por defecto, las del YAML)")
    args = ap.parse_args()

    with open(ROOT / args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = get_device()
    grafo_path = ROOT / cfg["grafo"]
    salida = ROOT / cfg["salida"]
    salida.mkdir(parents=True, exist_ok=True)

    obj = torch.load(grafo_path, weights_only=False)
    data = obj["data"]
    vs = vistas(data, inversas=cfg["inversas"])

    for nombre in ("train", "val", "test"):
        y = vs[nombre]["edge_label"]
        print(f"{nombre}: {y.numel()} semillas, {int(y.sum())} ilícitas")
    print(f"Dispositivo: {device}\n")

    semillas = cfg["semillas"] if args.semilla is None else [args.semilla]
    for semilla in semillas:
        print(f"--- semilla {semilla} ---")
        entrenar_una_semilla(cfg, grafo_path, data, vs, semilla, device, salida)
        print()


if __name__ == "__main__":
    main()