"""Etiqueta cada bucle del grafo por su edge_id (reinversión, conversión de moneda u otro) con el mismo código que lo construye."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data.amlworld import cargar, normalizar_importes, truncar, ventana_desarrollo

ROOT = Path(__file__).resolve().parents[1]
TIPOS = ["no_bucle", "reinversiones", "conversiones", "otros"]      # el código de cada tipo es su posición
PARTICIONES = ["train", "validacion", "test"]


def filas_del_grafo(cfg, csv):
    df = cargar(csv)
    df = truncar(df, dia=cfg["truncar_dia"])
    ventana = cfg.get("ventana") or {}
    return ventana_desarrollo(df, ventana.get("inicio"), ventana.get("fin")).reset_index(drop=True)


def comprobar(df, data, meta):
    """Para con error si alguna arista no tiene el origen, el destino, el importe o la etiqueta de su fila del CSV."""
    if len(df) != data.edge_index.size(1):
        raise ValueError(f"el CSV da {len(df)} filas y el grafo tiene {data.edge_index.size(1)} aristas")

    ei = data.edge_index.numpy()
    origen = df["Account"].map(meta["mapeo"]).to_numpy()
    destino = df["Account.1"].map(meta["mapeo"]).to_numpy()
    malas = np.flatnonzero((origen != ei[0]) | (destino != ei[1]))
    if len(malas) > 0:
        raise ValueError(f"{len(malas)} aristas con otro origen o destino que su fila, por ejemplo {malas[:5].tolist()}")

    col = meta["features_arista"].index("log_importe_usd")
    importe_grafo = data.edge_attr[:, col].numpy().astype(np.float64) * meta["std_e"][col] + meta["mu_e"][col]
    importe_csv = np.log1p(normalizar_importes(df, meta["a_usd"])["amount_usd"].to_numpy())
    malas = np.flatnonzero(np.logical_not(np.isclose(importe_grafo, importe_csv, rtol=1e-5, atol=1e-4)))
    if len(malas) > 0:
        raise ValueError(f"{len(malas)} aristas con otro importe que su fila, por ejemplo {malas[:5].tolist()}")

    if not np.array_equal(df["Is Laundering"].to_numpy(), data.edge_label.numpy()):
        raise ValueError("las etiquetas del CSV no coinciden con las del grafo")


def etiquetar(df, data):
    """0 no es bucle, 1 reinversión, 2 conversión de moneda, 3 otro bucle."""
    bucle = (data.edge_index[0] == data.edge_index[1]).numpy()
    if not np.array_equal(bucle, (df["Account"] == df["Account.1"]).to_numpy()):
        raise ValueError("los bucles del grafo no son las filas con Account == Account.1")
    tipo = np.zeros(len(bucle), dtype=np.int8)
    tipo[bucle] = 3
    tipo[bucle & (df["Payment Currency"] != df["Receiving Currency"]).to_numpy()] = 2
    tipo[bucle & (df["Payment Format"] == "Reinvestment").to_numpy()] = 1     # va la última: manda sobre conversión
    return tipo


def resumen(data, tipo):
    """Por partición: bucles de cada tipo, y transacciones con un origen o destino con un bucle de ese tipo visible."""
    s = data.edge_split.numpy()
    y = data.edge_label.numpy()
    o = data.edge_index[0].numpy()
    d = data.edge_index[1].numpy()

    res = {}
    for p in range(3):
        puntuadas = s == p
        fila = {"licitas": int((puntuadas & (y == 0)).sum()), "blanqueo": int((puntuadas & (y == 1)).sum())}
        for k in range(1, 4):
            con_bucle = np.zeros(data.num_nodes, dtype=bool)
            con_bucle[o[(tipo == k) & (s <= p)]] = True          # la vista de cada partición ve hasta su periodo
            punta = puntuadas & (con_bucle[o] | con_bucle[d])
            fila["bucles_" + TIPOS[k]] = int(((tipo == k) & puntuadas).sum())
            fila["con_" + TIPOS[k]] = {"licitas": int((punta & (y == 0)).sum()),
                                       "blanqueo": int((punta & (y == 1)).sum())}
        res[PARTICIONES[p]] = fila
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grafo", default="data/processed/amlworld_full.pt")
    ap.add_argument("--salida", default="data/processed/bucles_tipo.pt")
    ap.add_argument("--json", default="results/bucles_tipo.json")
    args = ap.parse_args()

    obj = torch.load(ROOT / args.grafo, weights_only=False)
    data, meta, cfg = obj["data"], obj["meta"], obj["config"]
    df = filas_del_grafo(cfg, ROOT / cfg["csv"])
    comprobar(df, data, meta)
    print("Origen, destino, importe y etiqueta de las", len(df), "aristas coinciden con su fila del CSV")

    tipo = etiquetar(df, data)
    for k in range(1, 4):
        print(f"{TIPOS[k]:14s} {int((tipo == k).sum())}")
    torch.save({"tipo": torch.from_numpy(tipo), "nombres": TIPOS, "grafo": args.grafo}, ROOT / args.salida)

    (ROOT / args.json).parent.mkdir(parents=True, exist_ok=True)
    with open(ROOT / args.json, "w", encoding="utf-8") as f:
        json.dump({"grafo": args.grafo, "csv": cfg["csv"], "tipos": TIPOS, "por_particion": resumen(data, tipo)},
                  f, indent=2, ensure_ascii=False)
    print(f"Etiquetas en {args.salida}, resumen en {args.json}")


if __name__ == "__main__":
    main()
