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

# Tipos de bucle de --por_tipo: (modo, tipo, código en las etiquetas de scripts/etiquetar_bucles.py, qué quita)
MODOS_TIPO = [("sin_reinversiones", "reinversiones", 1, "bucles con formato Reinvestment"),
              ("sin_conversiones", "conversiones", 2, "bucles con moneda pagada distinta de la recibida"),
              ("sin_otros", "otros", 3, "el resto de bucles")]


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


def cargar_tipos(ruta, data):
    """Lee las etiquetas de scripts/etiquetar_bucles.py y comprueba que son de este grafo."""
    tipo = torch.load(ruta, weights_only=False)["tipo"]
    if tipo.numel() != data.edge_index.size(1):
        raise ValueError("las etiquetas de los bucles no tienen una entrada por arista")
    if not torch.equal(tipo > 0, data.edge_index[0] == data.edge_index[1]):
        raise ValueError("las etiquetas de los bucles no coinciden con los bucles del grafo")
    return tipo


def al_azar(no_bucles, n, E, semilla):
    # n transacciones que no son bucles, elegidas al azar
    rng = np.random.default_rng(semilla)
    quitar = torch.zeros(E, dtype=torch.bool)
    quitar[rng.choice(no_bucles, n, replace=False)] = True
    return quitar


def media_desviacion(valores):
    v = np.array(valores)
    return {"auc_pr": [float(v[:, 0].mean()), float(v[:, 0].std(ddof=1))],
            "recall_fpr1": [float(v[:, 1].mean()), float(v[:, 1].std(ddof=1))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--salida", default="results/gnn/full_t10_sin_bucles")
    ap.add_argument("--repeticiones", type=int, default=3)
    ap.add_argument("--por_tipo", default=None,
                    help="etiquetas de scripts/etiquetar_bucles.py: prueba además cada tipo de bucle por separado")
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
    no_bucles = np.flatnonzero(torch.logical_not(bucle).numpy())
    bucles_test = bucle & (data.edge_split == 2)
    print(f"Bucles en la vista de test: {int(bucle.sum())} de {E}")
    print(f"De test: {int(bucles_test.sum())}, ilícitos: {int(data.edge_label[bucles_test].sum())}\n")

    # Qué se prueba: (modo, qué quita, qué quita por edge_id, nombre de su control al azar, semilla del azar)
    # La semilla del azar de cada repetición es [semilla del modelo] + esta + [repetición].
    modos = [("sin_bucles", "todos los bucles", bucle, "azar", [])]
    if args.por_tipo:
        tipo = cargar_tipos(ROOT / args.por_tipo, data)
        modos = [("sin_bucles", "todos los bucles", bucle, None, None)]      # sin azar: ya lo tiene la tanda normal
        for modo, nombre, k, descripcion in MODOS_TIPO:
            modos.append((modo, descripcion, tipo == k, "azar_" + nombre, [100 + k]))

    resultados = {"normal": []}
    quita = {"normal": "nada"}
    for modo, descripcion, mascara, control, semilla_azar in modos:
        n = int(mascara.sum())
        resultados[modo] = []
        quita[modo] = f"{descripcion} ({n})"
        if control:
            resultados[control] = []
            quita[control] = f"{n} transacciones que no son bucles, al azar (control de {modo})"
        print(f"{modo}: quita {n} transacciones ({descripcion})")
    print()

    for s in cfg["semillas"]:
        modelo = GINEAristas(data.x.size(1), data.edge_attr.size(1) + 1, **cfg["modelo"]).to(device)
        modelo.load_state_dict(torch.load(ROOT / cfg["salida"] / f"gnn_s{s}.pt", map_location=device))
        modelo.eval()
        with open(ROOT / cfg["salida"] / f"gnn_s{s}.json", encoding="utf-8") as f:
            oficial = json.load(f)["auc_pr"]

        auc, rec = evaluar_test(modelo, te, data, cfg, device, s)
        guardar(salida / f"normal_s{s}.json",
                {"semilla": s, "auc_pr": auc, "recall_fpr1": rec, "auc_pr_oficial": oficial, "quitadas": 0})
        resultados["normal"].append((auc, rec))
        print(f"s{s} {'normal':18s} AUC-PR {auc:.4f} (oficial {oficial:.4f})  recall@1% {rec:.3f}")
        if abs(auc - oficial) > 0.005:
            print("   AVISO: no cuadra con la oficial")

        for modo, descripcion, mascara, control, semilla_azar in modos:
            n = int(mascara.sum())
            auc, rec = evaluar_test(modelo, sin(te, mascara), data, cfg, device, s)
            guardar(salida / f"{modo}_s{s}.json", {"semilla": s, "auc_pr": auc, "recall_fpr1": rec,
                                                   "quita": quita[modo], "quitadas": n, "aristas_quitadas": 2 * n})
            resultados[modo].append((auc, rec))
            print(f"s{s} {modo:18s} AUC-PR {auc:.4f}  recall@1% {rec:.3f}")
            if not control:
                continue

            # Control: el mismo número de transacciones que no son bucles, al azar
            aucs, recs = [], []
            for r in range(args.repeticiones):
                quitar = al_azar(no_bucles, n, E, [s] + semilla_azar + [r])
                auc, rec = evaluar_test(modelo, sin(te, quitar), data, cfg, device, s)
                aucs.append(auc)
                recs.append(rec)
            guardar(salida / f"{control}_s{s}.json",
                    {"semilla": s, "auc_pr": float(np.mean(aucs)), "recall_fpr1": float(np.mean(recs)),
                     "auc_pr_reps": aucs, "recall_fpr1_reps": recs,
                     "quita": quita[control], "quitadas": n, "aristas_quitadas": 2 * n})
            resultados[control].append((np.mean(aucs), np.mean(recs)))
            print(f"s{s} {control:18s} AUC-PR {np.mean(aucs):.4f}  recall@1% {np.mean(recs):.3f}  (reps {np.round(aucs, 4)})")
        print()

    resumen = {"quita": quita}
    print("Media ± desviación:")
    for modo, valores in resultados.items():
        resumen[modo] = media_desviacion(valores)
        auc, rec = resumen[modo]["auc_pr"], resumen[modo]["recall_fpr1"]
        print(f"  {modo:18s} AUC-PR {auc[0]:.4f} ± {auc[1]:.4f}   recall@1% {rec[0]:.3f} ± {rec[1]:.3f}")
    guardar(salida / "resumen.json", resumen)


if __name__ == "__main__":
    main()
