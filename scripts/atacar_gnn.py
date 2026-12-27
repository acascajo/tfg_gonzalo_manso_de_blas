import argparse
import json
import time
from pathlib import Path
 
import numpy as np
import torch
import yaml
from torch_geometric.loader import LinkNeighborLoader
 
from src.attack.greedy import Vecindario, atacar, subgrafo_de_lote
from src.data.amlworld import vistas
from src.defense.filtro import Filtro
from src.eval.metrics import umbral_optimo_f1
from src.models.gnn import GINEAristas, attr_semillas
 
ROOT = Path(__file__).resolve().parents[1]
 
 
def subgrafo_para_visor(sub0):
    """Solo las transacciones originales (sentido 0) del subgrafo inicial, en listas."""
    m = sub0.edge_attr[:, 1] == 0
    return {"n_id": sub0.n_id.tolist(),
            "edge_index": sub0.edge_index[:, m].tolist(),
            "importe_esc": sub0.edge_attr[m, 0].tolist(),
            "semilla": sub0.semilla[:, 0].tolist()}
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / cfg["gnn"], encoding="utf-8") as f:
        cfg_gnn = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
 
    obj = torch.load(ROOT / cfg_gnn["grafo"], weights_only=False)
    data, meta = obj["data"], obj["meta"]
    sin_bucles = cfg_gnn.get("sin_bucles", False)          # el modelo se entrenó sin bucles: no los ve
    vs = vistas(data, inversas=True, sin_bucles=sin_bucles)
    te, va = vs["test"], vs["val"]

    defensa, dir_npz = None, ROOT / cfg_gnn["salida"]
    if cfg.get("defensa"):
        defensa = Filtro(data, meta, cfg["defensa"]["c"])
        te, va = defensa.filtrar(te), defensa.filtrar(va)
        dir_npz = ROOT / cfg["defensa"]["puntuaciones"]
        print(f"Defensa: ignorar relaciones nuevas y pequeñas, c = {cfg['defensa']['c']}")
    # Los vecinos que entran con cada cuenta que conecta el atacante salen del modelo: uno por capa
    num_vecinos = cfg_gnn["cargador"]["num_vecinos"]
    if "vecinos_cuentas_nuevas" in cfg and cfg["vecinos_cuentas_nuevas"] != num_vecinos[1]:
        raise ValueError(f"vecinos_cuentas_nuevas = {cfg['vecinos_cuentas_nuevas']} y el modelo usa {num_vecinos}")
    vec = Vecindario(te["data"], num_vecinos=num_vecinos)
    x_mula = torch.from_numpy(((0.0 - meta["mu_x"]) / meta["std_x"]).astype(np.float32))
    mu_e, std_e = meta["mu_e"][0], meta["std_e"][0]
 
    def escalar(usd):
        return float((np.log1p(usd) - mu_e) / std_e)
 
    ei = data.edge_index
    y_te = te["edge_label"].numpy()
    print(f"Dispositivo {device} | blanqueo en test: {int(y_te.sum())}\n")
 
    for semilla in cfg["semillas"]:
        rng = np.random.default_rng(semilla)
        modelo = GINEAristas(data.x.size(1), data.edge_attr.size(1) + 1, **cfg_gnn["modelo"]).to(device)
        modelo.load_state_dict(torch.load(ROOT / cfg_gnn["salida"] / f"gnn_s{semilla}.pt", map_location=device))
        modelo.eval()
 
        npz = np.load(dir_npz / f"gnn_s{semilla}.npz")
        umbral = umbral_optimo_f1(va["edge_label"].numpy(), npz["p_val"])
        detectadas = np.flatnonzero((y_te == 1) & (npz["p_test"] >= umbral))
        casos = detectadas if len(detectadas) <= cfg["max_casos"] else \
            np.sort(rng.choice(detectadas, cfg["max_casos"], replace=False))
        print(f"--- semilla {semilla} --- umbral {umbral:.3f} | detectadas {len(detectadas)} | atacadas {len(casos)}")
 
        torch.manual_seed(semilla)
        loader = LinkNeighborLoader(
            te["data"], num_neighbors=cfg_gnn["cargador"]["num_vecinos"],
            edge_label_index=te["edge_label_index"][:, casos], edge_label=te["edge_label"][casos],
            batch_size=1, shuffle=False,
        )
 
        resultados, t0 = [], time.perf_counter()
        for i, (pos, lote) in enumerate(zip(casos, loader)):
            t_caso = time.perf_counter()
            id_tx = int(te["edge_label_id"][pos])
            origen, destino = (int(v) for v in ei[:, id_tx])
            usd = float(np.expm1(data.edge_attr[id_tx, 0].item() * std_e + mu_e))
            a = attr_semillas(data, torch.tensor([id_tx]), True)               # [1, 2]
            sub0 = subgrafo_de_lote(lote)
            rng_caso = np.random.default_rng([semilla, id_tx])   # azar propio: un caso no cambia a los demás
 
            conocidas = torch.unique(ei[1, ei[0] == origen]).numpy()
            conocidas = conocidas[(conocidas != destino) & (conocidas != origen)]   # sin autopagos
            n_conocidas = len(conocidas)
            k = cfg["candidatos"]["conocidas"]
            if n_conocidas > k:
                conocidas = rng_caso.choice(conocidas, k, replace=False)
 
            traza = atacar(modelo, sub0, a, umbral, conocidas, usd, escalar, vec, x_mula, cfg, device, rng_caso,
                           defensa, sin_bucles)
            traza.update({"id_tx": id_tx, "origen": origen, "destino": destino, "importe_usd": usd,
                          "n_conocidas": n_conocidas,
                          "umbral": umbral, "segundos": time.perf_counter() - t_caso,
                          "detectada_en_subgrafo_fijo": traza["puntuacion_inicial"] >= umbral})
            if i < cfg["trazas_completas"]:
                traza["subgrafo"] = subgrafo_para_visor(sub0)
            resultados.append(traza)
 
            if (i + 1) % 20 == 0 or i + 1 == len(casos):
                exitos = np.mean([r["exito"] for r in resultados])
                print(f"  {i + 1}/{len(casos)} casos | evaden {100 * exitos:.0f} % | "
                      f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
 
        #Tasa de evasión por presupuesto
        validos = [r for r in resultados if r["detectada_en_subgrafo_fijo"]]
        recall0 = len(detectadas) / int(y_te.sum())
        curva = []
        print(f"\n  Casos válidos (detectados también con el subgrafo fijo): {len(validos)} de {len(resultados)}")
        print("  Presupuesto (% de lo escondido) | evaden | blanqueo que sigue detectando el banco")
        for b in cfg["presupuestos_curva"]:
            ev = float(np.mean([r["exito"] and r["coste_total"] <= b + 1e-9 for r in validos]))
            curva.append({"presupuesto": b, "evasion": ev, "recall_bajo_ataque": recall0 * (1 - ev)})
            print(f"  {100 * b:6.0f} %                         | {100 * ev:5.1f} % | "
                  f"{100 * recall0 * (1 - ev):5.1f} % (sin ataque: {100 * recall0:.1f} %)")
 
        dir_s = ROOT / cfg["salida"] / f"s{semilla}"
        dir_s.mkdir(parents=True, exist_ok=True)
        with open(dir_s / "casos.json", "w", encoding="utf-8") as f:
            json.dump(resultados, f, ensure_ascii=False)
        with open(dir_s / "resumen.json", "w", encoding="utf-8") as f:
            json.dump({"semilla": semilla, "umbral": umbral, "detectadas": int(len(detectadas)),
                       "atacadas": int(len(casos)), "validas": len(validos), "recall_sin_ataque": recall0,
                       "curva": curva, "minutos": (time.perf_counter() - t0) / 60,
                       "config": cfg}, f, indent=2, ensure_ascii=False)
        print()
 
 
if __name__ == "__main__":
    main()