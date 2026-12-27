"""Defensa 1 (ignorar relaciones nuevas y pequeñas al puntuar): lo que cuesta SIN ataque.

"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.amlworld import vistas
from src.defense.filtro import Filtro
from sklearn.metrics import average_precision_score

from src.eval.metrics import evaluar, umbral_optimo_f1
from src.models.gnn import GINEAristas, cargador, puntuar

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(ROOT / args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / cfg["gnn"], encoding="utf-8") as f:
        cfg_gnn = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c_carg = cfg_gnn["cargador"]

    obj = torch.load(ROOT / cfg_gnn["grafo"], weights_only=False)
    data, meta = obj["data"], obj["meta"]
    vs = vistas(data, inversas=True, sin_bucles=cfg_gnn.get("sin_bucles", False))
    y_va, y_te = vs["val"]["edge_label"].numpy(), vs["test"]["edge_label"].numpy()

    tabla = []
    for c in cfg["valores_c"]:
        filtro = Filtro(data, meta, c)
        va_f, te_f = filtro.filtrar(vs["val"]), filtro.filtrar(vs["test"])
        ign = {k: filtro.resumen(data, vs[k]) for k in ("val", "test")}
        t = ign["test"]
        print(f"=== c = {c} === vista de test: se ignoran {t['ignoradas']} de sus {t['transacciones']} "
              f"transacciones de validación y test "
              f"({100 * t['ignoradas'] / t['transacciones']:.1f} %), {t['ignoradas_blanqueo']} de ellas blanqueo")
        dir_c = ROOT / cfg["salida"] / f"c{c:g}"
        dir_c.mkdir(parents=True, exist_ok=True)

        for semilla in cfg["semillas"]:
            modelo = GINEAristas(data.x.size(1), data.edge_attr.size(1) + 1, **cfg_gnn["modelo"]).to(device)
            modelo.load_state_dict(torch.load(ROOT / cfg_gnn["salida"] / f"gnn_s{semilla}.pt", map_location=device))
            modelo.eval()

            # Sin defensa: las puntuaciones que ya guardó entrenar_gnn
            npz0 = np.load(ROOT / cfg_gnn["salida"] / f"gnn_s{semilla}.npz")
            res0 = evaluar(y_te, npz0["p_test"], umbral_optimo_f1(y_va, npz0["p_val"]))

            # Con defensa: mismo modelo, grafo filtrado; mismo muestreo que al entrenar (semilla fija)
            torch.manual_seed(semilla)
            t0 = time.perf_counter()
            p_va, _ = puntuar(modelo, cargador(va_f, c_carg["num_vecinos"], c_carg["lote_eval"], False),
                              va_f, data, True, device)
            p_te, t_te = puntuar(modelo, cargador(te_f, c_carg["num_vecinos"], c_carg["lote_eval"], False),
                                 te_f, data, True, device)
            umbral = umbral_optimo_f1(y_va, p_va)             # el banco recalibra el umbral en validación
            res = evaluar(y_te, p_te, umbral)
            # AUC-PR de VALIDACIÓN, con y sin defensa: es la que decide el c (test solo se mira al final)
            val = {"auc_pr_val": float(average_precision_score(y_va, p_va)),
                   "auc_pr_val_sin_defensa": float(average_precision_score(y_va, npz0["p_val"]))}
            res.update({"c": c, "semilla": semilla, "ignoradas": ign, "sin_defensa": res0, **val,
                        "t_puntuar_test": t_te, "t_total": time.perf_counter() - t0, "config": cfg})

            with open(dir_c / f"gnn_s{semilla}.json", "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, ensure_ascii=False, default=float)
            np.savez(dir_c / f"gnn_s{semilla}.npz", p_val=p_va, p_test=p_te)

            alertas, alertas0 = res["tp"] + res["fp"], res0["tp"] + res0["fp"]
            print(f"  semilla {semilla} | AUC-PR val {val['auc_pr_val_sin_defensa']:.4f} → {val['auc_pr_val']:.4f} | "
                  f"test {res0['auc_pr']:.4f} → {res['auc_pr']:.4f} | "
                  f"F1 {res0['f1']:.3f} → {res['f1']:.3f} | recall@1% {res0['recall_fpr1']:.3f} → "
                  f"{res['recall_fpr1']:.3f} | alertas {alertas0} → {alertas} | "
                  f"falsas alarmas {res0['fp']} → {res['fp']}", flush=True)
            tabla.append(res)

    # Resumen por c: media ± desviación muestral entre semillas
    print("\n  Para elegir c se mira VALIDACIÓN: el mayor c cuya AUC-PR de validación no baje más de un 5 %.")
    print("  c     | AUC-PR val sin → con | AUC-PR test sin → con | falsas alarmas test sin → con")
    for c in cfg["valores_c"]:
        filas = [r for r in tabla if r["c"] == c]
        v0 = [r["auc_pr_val_sin_defensa"] for r in filas]
        v1 = [r["auc_pr_val"] for r in filas]
        a0 = [r["sin_defensa"]["auc_pr"] for r in filas]
        a1 = [r["auc_pr"] for r in filas]
        f0 = [r["sin_defensa"]["fp"] for r in filas]
        f1 = [r["fp"] for r in filas]
        sd = (lambda v: np.std(v, ddof=1) if len(v) > 1 else 0.0)
        print(f"  {c:<5} | {np.mean(v0):.4f} → {np.mean(v1):.4f} ({100 * (np.mean(v1) / np.mean(v0) - 1):+.1f} %) | "
              f"{np.mean(a0):.4f} ± {sd(a0):.4f} → {np.mean(a1):.4f} ± {sd(a1):.4f} | "
              f"{np.mean(f0):.0f} → {np.mean(f1):.0f}")


if __name__ == "__main__":
    main()
