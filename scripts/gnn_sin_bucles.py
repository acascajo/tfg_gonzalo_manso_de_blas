"""Cuánto depende la GNN de los bucles: se puntúa test quitando del grafo las transacciones de una cuenta a sí misma."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score

from src.data.amlworld import vistas
from src.eval.metrics import recall_a_fpr
from src.models.gnn import GINEAristas, cargador, puntuar

ROOT = Path(__file__).resolve().parents[1]


def sin(vista, quitar):
    # quitar va por edge_id, así se quitan las dos copias de cada transacción.
    grafo = vista["data"]
    nueva = dict(vista)
    quedan = torch.logical_not(quitar[grafo.edge_id])
    nueva["data"] = grafo.edge_subgraph(quedan).contiguous()
    return nueva


def evaluar_test(modelo, vista, data, cfg, device, semilla):
    torch.manual_seed(semilla)
    loader = cargador(vista, cfg["cargador"]["num_vecinos"], cfg["cargador"]["lote_eval"], shuffle=False)
    p, _ = puntuar(modelo, loader, vista, data, True, device)
    y = vista["edge_label"].numpy()
    return float(average_precision_score(y, p)), recall_a_fpr(y, p)


def guardar(ruta, res):
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--salida", default="results/gnn/full_t10_sin_bucles")
    ap.add_argument("--repeticiones", type=int, default=3)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    salida = ROOT / args.salida
    salida.mkdir(parents=True, exist_ok=True)

    data = torch.load(ROOT / cfg["grafo"], weights_only=False)["data"]
    te = vistas(data, inversas=True)["test"]

    E = data.edge_index.size(1)
    bucle = data.edge_index[0] == data.edge_index[1]
    n = int(bucle.sum())
    no_bucles = np.flatnonzero(~bucle.numpy())
    bucles_test = bucle & (data.edge_split == 2)
    print(f"Bucles en la vista de test: {n} de {E} ({100 * n / E:.1f} %)")
    print(f"De test: {int(bucles_test.sum())}, ilícitos: {int(data.edge_label[bucles_test].sum())}\n")

    resultados = {"normal": [], "sin_bucles": [], "azar": []}
    for s in cfg["semillas"]:
        modelo = GINEAristas(data.x.size(1), data.edge_attr.size(1) + 1, **cfg["modelo"]).to(device)
        modelo.load_state_dict(torch.load(ROOT / cfg["salida"] / f"gnn_s{s}.pt", map_location=device))
        modelo.eval()
        with open(ROOT / cfg["salida"] / f"gnn_s{s}.json", encoding="utf-8") as f:
            oficial = json.load(f)["auc_pr"]

        # 1) normal
        auc, rec = evaluar_test(modelo, te, data, cfg, device, s)
        guardar(salida / f"normal_s{s}.json",
                {"semilla": s, "auc_pr": auc, "recall_fpr1": rec, "auc_pr_oficial": oficial, "quitadas": 0})
        resultados["normal"].append((auc, rec))
        print(f"s{s} normal      AUC-PR {auc:.4f} (oficial {oficial:.4f})  recall@1% {rec:.3f}")
        if abs(auc - oficial) > 0.005:
            print("   AVISO: no cuadra con la oficial")

        # 2) sin bucles
        auc, rec = evaluar_test(modelo, sin(te, bucle), data, cfg, device, s)
        guardar(salida / f"sin_bucles_s{s}.json", {"semilla": s, "auc_pr": auc, "recall_fpr1": rec, "quitadas": n})
        resultados["sin_bucles"].append((auc, rec))
        print(f"s{s} sin bucles  AUC-PR {auc:.4f}  recall@1% {rec:.3f}")

        # 3) quitar el mismo número de transacciones que no son bucles, al azar
        aucs, recs = [], []
        for r in range(args.repeticiones):
            rng = np.random.default_rng([s, r])
            quitar = torch.zeros(E, dtype=torch.bool)
            quitar[rng.choice(no_bucles, n, replace=False)] = True
            auc, rec = evaluar_test(modelo, sin(te, quitar), data, cfg, device, s)
            aucs.append(auc)
            recs.append(rec)
        guardar(salida / f"azar_s{s}.json",
                {"semilla": s, "auc_pr": float(np.mean(aucs)), "recall_fpr1": float(np.mean(recs)),
                 "auc_pr_reps": aucs, "recall_fpr1_reps": recs, "quitadas": n})
        resultados["azar"].append((np.mean(aucs), np.mean(recs)))
        print(f"s{s} azar        AUC-PR {np.mean(aucs):.4f}  recall@1% {np.mean(recs):.3f}  (reps {np.round(aucs, 4)})\n")

    print("Media ± desviación:")
    for modo, valores in resultados.items():
        v = np.array(valores)
        print(f"  {modo:10s} AUC-PR {v[:, 0].mean():.4f} ± {v[:, 0].std(ddof=1):.4f}   "
              f"recall@1% {v[:, 1].mean():.3f} ± {v[:, 1].std(ddof=1):.3f}")


if __name__ == "__main__":
    main()
