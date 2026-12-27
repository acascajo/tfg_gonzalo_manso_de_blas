import argparse
import json
from collections import Counter
from pathlib import Path
 
import numpy as np
import torch
import yaml
from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader
 
from src.data.amlworld import vistas
from src.defense.filtro import Filtro
from src.eval.metrics import umbral_optimo_f1
from src.models.gnn import GINEAristas, attr_semillas
 
ROOT = Path(__file__).resolve().parents[1]
 
 
def insertar_ataque(G, pasos, origen, importe_usd, escalar, x_mula, defensa=None):
    """Copia del grafo de la vista con las transacciones del ataque (y sus copias al revés).
    Con `defensa`, no entran los pagos que el banco ignoraría."""
    if defensa is not None:
        pasos = [p for p in pasos if not defensa.ignora_pago(
            *((p["cuenta"], origen) if p["tipo"] == "recibe_de_mula" else (origen, p["cuenta"])),
            p["importe_frac"] * importe_usd)]
        if not pasos:
            return G
    n = G.x.size(0)
    mulas = sorted({p["cuenta"] for p in pasos if p["cuenta"] < 0}, reverse=True)   # -1, -2, ...
    pos_mula = {m: n + i for i, m in enumerate(mulas)}
    x = torch.cat([G.x, x_mula.view(1, -1).repeat(len(mulas), 1)]) if mulas else G.x
 
    ei, ea = [], []
    for p in pasos:
        otra = pos_mula.get(p["cuenta"], p["cuenta"])
        de, a = (otra, origen) if p["tipo"] == "recibe_de_mula" else (origen, otra)
        esc = escalar(p["importe_frac"] * importe_usd)
        ei += [[de, a], [a, de]]
        ea += [[esc, 0.0], [esc, 1.0]]
    ei = torch.tensor(ei).t()
    ea = torch.tensor(ea, dtype=G.edge_attr.dtype)
    return Data(x=x,
                edge_index=torch.cat([G.edge_index, ei], dim=1).contiguous(),
                edge_attr=torch.cat([G.edge_attr, ea]).contiguous(),
                edge_id=torch.cat([G.edge_id, torch.full((ei.size(1),), -1)]))
 
 
@torch.no_grad()
def puntuar_repetido(modelo, G, origen, destino, a, num_vecinos, repeticiones, device):
    """Puntuación de la transacción origen → destino en `repeticiones` muestreos al azar."""
    loader = LinkNeighborLoader(G, num_neighbors=num_vecinos,
                                edge_label_index=torch.tensor([[origen], [destino]]),
                                edge_label=torch.tensor([1]), batch_size=1)
    ps = []
    for r in range(repeticiones):
        torch.manual_seed(1000 + r)
        b = next(iter(loader)).to(device)
        logit = modelo(b.x, b.edge_index, b.edge_attr, b.edge_label_index, a.to(device))
        ps.append(torch.sigmoid(logit).item())
    return np.array(ps)
 
 
def resumir(casos, umbral):
    """Cifras del ataque para la memoria."""
    validos = [c for c in casos if c["detectada_en_subgrafo_fijo"]]
    exitos = [c for c in validos if c["exito"]]
    pasos = [len(c["pasos"]) for c in exitos]
    acciones = Counter(p["tipo"] + (" (mula nueva)" if p["mula_nueva"] else "") for c in exitos for p in c["pasos"])
    print(f"  Éxitos: {len(exitos)} de {len(validos)} | pasos por éxito: mediana {np.median(pasos):.0f}, "
          f"máx. {max(pasos)} | coste mediano {100 * np.median([c['coste_total'] for c in exitos]):.0f} %")
    print("  Acciones usadas en los éxitos: " + ", ".join(f"{k} {v}" for k, v in acciones.most_common()))
    print("  Éxito según la puntuación inicial:")
    for lo, hi in [(umbral, 0.6), (0.6, 0.9), (0.9, 0.99), (0.99, 1.01)]:
        g = [c for c in validos if lo <= c["puntuacion_inicial"] < hi]
        if g:
            print(f"    {lo:.2f}–{min(hi, 1):.2f}: {len(g):3d} casos, evaden {100 * np.mean([c['exito'] for c in g]):.0f} %")
    fines = Counter(c["fin"] for c in validos if not c["exito"])
    print("  Por qué paran los que no evaden: " + ", ".join(f"{k} {v}" for k, v in fines.items()))
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--repeticiones", type=int, default=5)
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / cfg["gnn"], encoding="utf-8") as f:
        cfg_gnn = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_vecinos = cfg_gnn["cargador"]["num_vecinos"]
 
    obj = torch.load(ROOT / cfg_gnn["grafo"], weights_only=False)
    data, meta = obj["data"], obj["meta"]
    vs = vistas(data, inversas=True, sin_bucles=cfg_gnn.get("sin_bucles", False))
    G, va = vs["test"]["data"], vs["val"]
    defensa, dir_npz = None, ROOT / cfg_gnn["salida"]
    if cfg.get("defensa"):                          # el banco puntúa con el grafo filtrado
        defensa = Filtro(data, meta, cfg["defensa"]["c"])
        G = defensa.filtrar(vs["test"])["data"]
        dir_npz = ROOT / cfg["defensa"]["puntuaciones"]
    x_mula = torch.from_numpy(((0.0 - meta["mu_x"]) / meta["std_x"]).astype(np.float32))
    mu_e, std_e = meta["mu_e"][0], meta["std_e"][0]
 
    def escalar(usd):
        return float((np.log1p(usd) - mu_e) / std_e)
 
    for semilla in cfg["semillas"]:
        dir_s = ROOT / cfg["salida"] / f"s{semilla}"
        with open(dir_s / "casos.json", encoding="utf-8") as f:
            casos = json.load(f)
        modelo = GINEAristas(data.x.size(1), data.edge_attr.size(1) + 1, **cfg_gnn["modelo"]).to(device)
        modelo.load_state_dict(torch.load(ROOT / cfg_gnn["salida"] / f"gnn_s{semilla}.pt", map_location=device))
        modelo.eval()
        npz = np.load(dir_npz / f"gnn_s{semilla}.npz")
        umbral = umbral_optimo_f1(va["edge_label"].numpy(), npz["p_val"])
 
        print(f"--- semilla {semilla} --- umbral {umbral:.3f}")
        resumir(casos, umbral)
 
        exitos = [c for c in casos if c["detectada_en_subgrafo_fijo"] and c["exito"]]
        filas = []
        for c in exitos:
            a = attr_semillas(data, torch.tensor([c["id_tx"]]), True)
            p_limpio = puntuar_repetido(modelo, G, c["origen"], c["destino"], a, num_vecinos,
                                        args.repeticiones, device)
            G2 = insertar_ataque(G, c["pasos"], c["origen"], c["importe_usd"], escalar, x_mula, defensa)
            p_atacado = puntuar_repetido(modelo, G2, c["origen"], c["destino"], a, num_vecinos,
                                         args.repeticiones, device)
            filas.append({"id_tx": c["id_tx"], "p_fijo_final": c["puntuacion_final"],
                          "p_limpio": p_limpio.tolist(), "p_atacado": p_atacado.tolist(),
                          "detectada_sin_ataque": float(np.mean(p_limpio >= umbral)),
                          "escondida_con_ataque": float(np.mean(p_atacado < umbral))})
 
        det = np.mean([f["detectada_sin_ataque"] for f in filas])
        esc = np.mean([f["escondida_con_ataque"] for f in filas])
        siempre = np.mean([f["escondida_con_ataque"] == 1.0 for f in filas])
        print(f"\n  Verificación con vecinos al azar ({args.repeticiones} repeticiones, {len(filas)} éxitos):")
        print(f"    sin ataque, se detectan en el {100 * det:.0f} % de las repeticiones")
        print(f"    con ataque, siguen escondidas en el {100 * esc:.0f} % de las repeticiones "
              f"(en todas: {100 * siempre:.0f} % de los casos)")
        # Curva verificada: cada caso cuenta por la fracción de repeticiones en que sigue escondido
        validos = [c for c in casos if c["detectada_en_subgrafo_fijo"]]
        tasa = {f["id_tx"]: f["escondida_con_ataque"] for f in filas}
        curva = []
        print("  Curva verificada (presupuesto → evaden con vecinos al azar):")
        for b in cfg["presupuestos_curva"]:
            ev = float(np.mean([tasa.get(c["id_tx"], 0.0) if c["exito"] and c["coste_total"] <= b + 1e-9 else 0.0
                                for c in validos]))
            curva.append({"presupuesto": b, "evasion_verificada": ev})
            print(f"    {100 * b:5.0f} % → {100 * ev:5.1f} %")
        print()
        with open(dir_s / "verificacion.json", "w", encoding="utf-8") as f:
            json.dump({"semilla": semilla, "umbral": umbral, "repeticiones": args.repeticiones,
                       "detectadas_sin_ataque": det, "escondidas_con_ataque": esc,
                       "escondidas_siempre": siempre, "curva_verificada": curva, "casos": filas}, f, indent=2)
 
 
if __name__ == "__main__":
    main()