"""Comprueba que el subgrafo fijo del ataque da la misma puntuación que el grafo completo con los mismos pagos.

Para que la comparación sea exacta, sin muestreo: todos los vecinos en cada salto, en CPU y en float64.
Casos: los primeros que caben en --max_aristas (con todos los vecinos), en el orden en que los ataca
atacar_gnn con esa semilla. En cada caso, dos secuencias de pagos:
  - la que elige el greedy (con los límites del modelo, como el ataque de verdad);
  - una forzada: conectar al origen una cuenta a 2 saltos, otra a 3, otra de fuera del subgrafo
    (con 100 filas entrantes o menos) y pagar y cobrar de una mula nueva.
El subgrafo fijo se reconstruye con esos pagos y se compara con el grafo completo con los mismos pagos
(LinkNeighborLoader sobre el grafo de la vista). Además, comprueba que no queda ningún bucle.

    python -m scripts.comprobar_subgrafo_fijo --config configs/ataque_full_sin_bucles.yaml
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch_geometric.loader import LinkNeighborLoader

from scripts.verificar_ataque import insertar_ataque
from src.attack.greedy import Accion, Vecindario, aplicar, atacar, niveles, subgrafo_de_lote
from src.data.amlworld import vistas
from src.eval.metrics import umbral_optimo_f1
from src.models.gnn import GINEAristas, attr_semillas

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")


def lote(G, num_vecinos, origen, destino):
    torch.manual_seed(0)
    return next(iter(LinkNeighborLoader(G, num_neighbors=num_vecinos, edge_label_index=torch.tensor([[origen], [destino]]),
                                        edge_label=torch.tensor([1]), batch_size=1)))


@torch.no_grad()
def logit(modelo, x, edge_index, edge_attr, semilla, a):
    return float(modelo(x.double(), edge_index, edge_attr.double(), semilla, a.double())[0])


def aristas_con_todos(ptr, fuentes, origen, destino, capas, tope):
    """Aristas del subgrafo con todos los vecinos: las que llegan a las cuentas de los saltos 0 a capas - 1."""
    nivel = {origen, destino}
    vistos = set(nivel)
    total = 0
    for _ in range(capas):
        sig = set()
        for v in nivel:
            total += int(ptr[v + 1] - ptr[v])
            if total > tope:
                return total
            sig.update(fuentes[ptr[v]:ptr[v + 1]].tolist())
        nivel = sig - vistos
        vistos |= sig
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ataque_full_sin_bucles.yaml")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--casos", type=int, default=24)
    ap.add_argument("--max_aristas", type=int, default=50000)
    ap.add_argument("--salida", default=None, help="JSON con el detalle (opcional)")
    args = ap.parse_args()

    with open(ROOT / args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / cfg["gnn"], encoding="utf-8") as f:
        cfg_gnn = yaml.safe_load(f)
    sin_bucles = cfg_gnn.get("sin_bucles", False)
    num_vecinos = cfg_gnn["cargador"]["num_vecinos"]
    capas = len(num_vecinos)
    todos = [-1] * capas

    obj = torch.load(ROOT / cfg_gnn["grafo"], weights_only=False)
    data, meta = obj["data"], obj["meta"]
    vs = vistas(data, inversas=True, sin_bucles=sin_bucles)
    te, va = vs["test"], vs["val"]
    G = te["data"]
    mu_e, std_e = meta["mu_e"][0], meta["std_e"][0]
    x_mula = torch.from_numpy(((0.0 - meta["mu_x"]) / meta["std_x"]).astype(np.float32))
    ei = data.edge_index

    def escalar(usd):
        return float((np.log1p(usd) - mu_e) / std_e)

    # Filas que llegan a cada cuenta en la vista, para medir el subgrafo con todos los vecinos
    orden = torch.argsort(G.edge_index[1], stable=True)
    fuentes = G.edge_index[0, orden].numpy()
    ptr = np.zeros(data.num_nodes + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(np.bincount(G.edge_index[1].numpy(), minlength=data.num_nodes))

    s = args.semilla
    modelo = GINEAristas(data.x.size(1), data.edge_attr.size(1) + 1, **cfg_gnn["modelo"])
    modelo.load_state_dict(torch.load(ROOT / cfg_gnn["salida"] / f"gnn_s{s}.pt", map_location=CPU))
    modelo.eval()
    modelo64 = GINEAristas(data.x.size(1), data.edge_attr.size(1) + 1, **cfg_gnn["modelo"]).double()
    modelo64.load_state_dict(torch.load(ROOT / cfg_gnn["salida"] / f"gnn_s{s}.pt", map_location=CPU))
    modelo64.eval()

    # Los mismos casos y en el mismo orden que atacar_gnn
    npz = np.load(ROOT / cfg_gnn["salida"] / f"gnn_s{s}.npz")
    umbral = umbral_optimo_f1(va["edge_label"].numpy(), npz["p_val"])
    y_te = te["edge_label"].numpy()
    rng = np.random.default_rng(s)
    detectadas = np.flatnonzero((y_te == 1) & (npz["p_test"] >= umbral))
    casos = detectadas if len(detectadas) <= cfg["max_casos"] else \
        np.sort(rng.choice(detectadas, cfg["max_casos"], replace=False))
    torch.manual_seed(s)
    loader = LinkNeighborLoader(G, num_neighbors=num_vecinos, edge_label_index=te["edge_label_index"][:, casos],
                                edge_label=te["edge_label"][casos], batch_size=1, shuffle=False)
    vec_modelo = Vecindario(G, num_vecinos=num_vecinos)
    vec_todos = Vecindario(G, num_vecinos=todos)
    print(f"Modelo {cfg['gnn']} ({capas} capas, {num_vecinos}), sin bucles: {sin_bucles} | "
          f"{len(casos)} casos detectados (semilla {s})\n")

    filas, saltados, peor = [], 0, 0.0
    for pos, lote_modelo in zip(casos, loader):           # recorrer todos: el muestreo queda como en atacar_gnn
        if len(filas) == args.casos:
            break
        id_tx = int(te["edge_label_id"][pos])
        origen, destino = (int(v) for v in ei[:, id_tx])
        n_aristas = aristas_con_todos(ptr, fuentes, origen, destino, capas, args.max_aristas)
        if n_aristas > args.max_aristas:
            saltados += 1
            continue
        usd = float(np.expm1(data.edge_attr[id_tx, 0].item() * std_e + mu_e))
        a = attr_semillas(data, torch.tensor([id_tx]), True)

        # 1) La secuencia que elige el greedy, como en atacar_gnn
        rng_caso = np.random.default_rng([s, id_tx])
        conocidas = torch.unique(ei[1, ei[0] == origen]).numpy()
        conocidas = conocidas[(conocidas != destino) & (conocidas != origen)]
        if len(conocidas) > cfg["candidatos"]["conocidas"]:
            conocidas = rng_caso.choice(conocidas, cfg["candidatos"]["conocidas"], replace=False)
        traza = atacar(modelo, subgrafo_de_lote(lote_modelo), a, umbral, conocidas, usd, escalar, vec_modelo,
                       x_mula, cfg, CPU, rng_caso, None, sin_bucles)
        pasos_greedy = [{"tipo": p["tipo"], "cuenta": p["cuenta"], "importe_frac": p["importe_frac"],
                         "mula_nueva": p["mula_nueva"]} for p in traza["pasos"]]

        # 2) La forzada: a 2 saltos, a 3, de fuera y una mula
        sub0 = subgrafo_de_lote(lote(G, todos, origen, destino))
        nivel = niveles(sub0.edge_index, sub0.semilla.view(-1), sub0.x.size(0))
        pasos_forzados, falta = [], []
        for d in (2, 3):
            ids = sorted(int(sub0.n_id[p]) for p in torch.nonzero(nivel == d).view(-1).tolist())
            ids = [c for c in ids if c != origen and c != destino]
            if ids:
                pasos_forzados.append({"tipo": "paga_ajena", "cuenta": ids[0], "importe_frac": 0.1,
                                       "mula_nueva": False, "distancia": d})
            else:
                falta.append(f"no hay cuenta a {d} saltos")
        dentro = set(sub0.n_id.tolist())
        rng_fuera = np.random.default_rng(id_tx)
        for c in rng_fuera.permutation(data.num_nodes):
            c = int(c)
            if c not in dentro and ptr[c + 1] - ptr[c] <= 100:
                pasos_forzados.append({"tipo": "paga_ajena", "cuenta": c, "importe_frac": 0.1,
                                       "mula_nueva": False, "distancia": "fuera"})
                break
        pasos_forzados.append({"tipo": "paga_mula", "cuenta": -1, "importe_frac": 0.1, "mula_nueva": True})
        pasos_forzados.append({"tipo": "recibe_de_mula", "cuenta": -1, "importe_frac": 0.1, "mula_nueva": False})

        fila = {"id_tx": id_tx, "aristas_con_todos": n_aristas, "falta": falta}
        for nombre, pasos in [("greedy", pasos_greedy), ("forzada", pasos_forzados)]:
            sub = sub0
            for p in pasos:
                acc = Accion(p["tipo"], p["cuenta"], p["importe_frac"], 0.0, p["mula_nueva"])
                sub = aplicar(sub, acc, int(sub0.semilla[0, 0]), usd, escalar, vec_todos, x_mula,
                              np.random.default_rng(0), {})
            G2 = insertar_ataque(G, pasos, origen, usd, escalar, x_mula)
            b = lote(G2, todos, origen, destino)
            z_fijo = logit(modelo64, sub.x, sub.edge_index, sub.edge_attr, sub.semilla, a)
            z_completo = logit(modelo64, b.x, b.edge_index, b.edge_attr, b.edge_label_index, a)
            dif = abs(z_fijo - z_completo)
            bucles = int((sub.edge_index[0] == sub.edge_index[1]).sum()) + int((b.edge_index[0] == b.edge_index[1]).sum())
            fila[nombre] = {"pasos": len(pasos), "logit_fijo": z_fijo, "logit_completo": z_completo, "diferencia": dif,
                            "aristas_fijo": int(sub.edge_index.size(1)), "aristas_completo": int(b.edge_index.size(1)),
                            "bucles": bucles}
            peor = max(peor, dif)
        filas.append(fila)
        g, fz = fila["greedy"], fila["forzada"]
        print(f"caso {id_tx:8d} ({n_aristas:6d} aristas) | greedy {g['pasos']:2d} pasos, dif {g['diferencia']:.1e}, "
              f"bucles {g['bucles']} | forzada {fz['pasos']} pasos, dif {fz['diferencia']:.1e}, bucles {fz['bucles']}"
              + (f" | {', '.join(falta)}" if falta else ""))
        if g["diferencia"] >= 1e-6 or fz["diferencia"] >= 1e-6:
            print("\nFALLA: la puntuación del subgrafo fijo no es la del grafo completo en este caso. Paro.")
            break

    print(f"\nCasos comprobados: {len(filas)} (saltados por tamaño antes de llegar: {saltados}) | "
          f"diferencia máxima: {peor:.2e} | con bucles: {sum(f['greedy']['bucles'] + f['forzada']['bucles'] for f in filas)}")
    if args.salida:
        with open(args.salida, "w", encoding="utf-8") as f:
            json.dump({"config": args.config, "semilla": s, "max_aristas": args.max_aristas, "casos": filas,
                       "diferencia_maxima": peor}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
