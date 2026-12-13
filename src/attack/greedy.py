"""Ataque greedy con coste contra la GNN.
"""
import numpy as np
import torch
from torch_geometric.data import Batch, Data


class Subgrafo:
    """Subgrafo fijo de una transacción, que el atacante va modificando."""

    def __init__(self, x, edge_index, edge_attr, n_id, semilla, cargados):
        self.x = x
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.n_id = n_id                # id global de cada cuenta; las mulas son negativas
        self.semilla = semilla          # posiciones locales de origen y destino
        self.cargados = cargados        # cuentas que ya tienen dentro sus propios vecinos

    def a_data(self):
        return Data(x=self.x, edge_index=self.edge_index, edge_attr=self.edge_attr,
                    edge_label_index=self.semilla)

    def posicion(self, n_id):
        pos = (self.n_id == n_id).nonzero()
        return int(pos[0]) if len(pos) > 0 else None


def subgrafo_de_lote(batch):
    """El Subgrafo de un lote de LinkNeighborLoader con una sola transacción."""
    # Con 2 saltos, las cuentas del segundo salto llegan sin sus vecinos
    cargados = frozenset(batch.edge_index[1].unique().tolist()) | \
        frozenset(batch.edge_label_index.view(-1).tolist())
    return Subgrafo(batch.x, batch.edge_index, batch.edge_attr, batch.n_id.clone(),
                    batch.edge_label_index.clone(), cargados)


class Vecindario:
    """Aristas de la vista ordenadas por destino, para saber quién paga a cada cuenta."""

    def __init__(self, grafo_vista, max_vecinos=100):
        ei = grafo_vista.edge_index
        orden = torch.argsort(ei[1], stable=True)
        cuenta = torch.bincount(ei[1], minlength=grafo_vista.num_nodes)
        self.fuente = ei[0, orden]
        self.attr = grafo_vista.edge_attr[orden]
        self.ptr = torch.zeros(grafo_vista.num_nodes + 1, dtype=torch.long)
        self.ptr[1:] = torch.cumsum(cuenta, 0)
        self.x_global = grafo_vista.x
        self.max_vecinos = max_vecinos

    def entrantes(self, d, rng):
        """Hasta max_vecinos aristas que llegan a la cuenta d."""
        idx = np.arange(int(self.ptr[d]), int(self.ptr[d + 1]))
        if len(idx) > self.max_vecinos:
            idx = np.sort(rng.choice(idx, self.max_vecinos, replace=False))
        idx = torch.from_numpy(idx)
        return self.fuente[idx], self.attr[idx]


class Accion:
    def __init__(self, tipo, cuenta, frac, coste, mula_nueva=False):
        self.tipo = tipo                # paga_conocida | paga_ajena | paga_mula | recibe_de_mula
        self.cuenta = cuenta
        self.frac = frac                # importe, en fracción de lo que se esconde
        self.coste = coste
        self.mula_nueva = mula_nueva


def con_cuenta(sub, n_id, vec, x_mula, rng):
    """(subgrafo, posición) con la cuenta n_id dentro y con sus propios vecinos.
    """
    pos = sub.posicion(n_id)
    if pos is not None and pos in sub.cargados:
        return sub, pos

    x, n_id_t, ei, ea = sub.x, sub.n_id, sub.edge_index, sub.edge_attr
    if pos is None:
        x_nueva = x_mula if n_id < 0 else vec.x_global[n_id]
        x = torch.cat([x, x_nueva.view(1, -1)])
        n_id_t = torch.cat([n_id_t, torch.tensor([n_id])])
        pos = x.size(0) - 1

    if n_id >= 0:
        fuentes, attr_f = vec.entrantes(n_id, rng)
        if len(fuentes) > 0:
            mapa = {int(v): i for i, v in enumerate(n_id_t.tolist())}
            locales, x_extra, id_extra = [], [], []
            for f in fuentes.tolist():
                if f not in mapa:
                    mapa[f] = x.size(0) + len(x_extra)
                    x_extra.append(vec.x_global[f])
                    id_extra.append(f)
                locales.append(mapa[f])
            if x_extra:
                x = torch.cat([x, torch.stack(x_extra)])
                n_id_t = torch.cat([n_id_t, torch.tensor(id_extra)])
            nuevas = torch.stack([torch.tensor(locales), torch.full((len(locales),), pos)])
            ei = torch.cat([ei, nuevas], dim=1)
            ea = torch.cat([ea, attr_f.to(ea.dtype)])
    return Subgrafo(x, ei, ea, n_id_t, sub.semilla, sub.cargados | {pos}), pos


def con_pago(sub, de, a, importe_esc):
    """Subgrafo con un pago de → a y su copia al revés."""
    nuevas = torch.tensor([[de, a], [a, de]])
    attr = torch.tensor([[importe_esc, 0.0], [importe_esc, 1.0]], dtype=sub.edge_attr.dtype)
    return Subgrafo(sub.x, torch.cat([sub.edge_index, nuevas], dim=1),
                    torch.cat([sub.edge_attr, attr]), sub.n_id, sub.semilla, sub.cargados)


def aplicar(sub, acc, origen_local, importe_usd, escalar, vec, x_mula, rng, cache,
            defensa=None, origen_global=None):
    """El subgrafo después de la acción.
    """
    if defensa is not None:
        de, a = (acc.cuenta, origen_global) if acc.tipo == "recibe_de_mula" else (origen_global, acc.cuenta)
        if defensa.ignora_pago(de, a, acc.frac * importe_usd):
            return sub
    if acc.cuenta not in cache:
        cache[acc.cuenta] = con_cuenta(sub, acc.cuenta, vec, x_mula, rng)
    sub_c, otra = cache[acc.cuenta]
    esc = escalar(acc.frac * importe_usd)
    if acc.tipo == "recibe_de_mula":
        return con_pago(sub_c, otra, origen_local, esc)
    return con_pago(sub_c, origen_local, otra, esc)


def candidatos(conocidas, n_cuentas, mulas, sig_mula, cfg, rng):
    """Acciones que se prueban en un paso."""
    c = cfg["coste"]
    alfa, beta, gamma, delta = c["alfa"], c["beta"], c["gamma"], c["comision_mula"]
    ajenas = rng.integers(n_cuentas, size=cfg["candidatos"]["ajenas"])
    out = []
    for frac in cfg["importes"]:
        mula = alfa + delta * frac
        for d in conocidas:
            out.append(Accion("paga_conocida", int(d), frac, alfa + gamma * frac))
        for d in ajenas:
            out.append(Accion("paga_ajena", int(d), frac, alfa + gamma * frac))
        for m in mulas:
            out.append(Accion("paga_mula", m, frac, mula))
            out.append(Accion("recibe_de_mula", m, frac, mula))
        if len(mulas) < cfg["candidatos"]["max_mulas"]:
            out.append(Accion("paga_mula", sig_mula, frac, mula + beta, True))
            out.append(Accion("recibe_de_mula", sig_mula, frac, mula + beta, True))
    return out


@torch.no_grad()
def puntuar_varios(modelo, subs, a_semilla, device, por_lote=128):
    """Probabilidad de la transacción en cada subgrafo de la lista."""
    ps = []
    for i in range(0, len(subs), por_lote):
        lote = Batch.from_data_list([s.a_data() for s in subs[i:i + por_lote]]).to(device)
        a = a_semilla.to(device).repeat(lote.num_graphs, 1)
        logits = modelo(lote.x, lote.edge_index, lote.edge_attr, lote.edge_label_index, a)
        ps.append(torch.sigmoid(logits).cpu())
    return torch.cat(ps).numpy()


def atacar(modelo, sub0, a_semilla, umbral, conocidas, importe_usd, escalar,
           vec, x_mula, cfg, device, rng, defensa=None):
    """Ataca una transacción. Devuelve la traza del caso."""
    origen_local = int(sub0.semilla[0, 0])
    origen_global = int(sub0.n_id[origen_local])
    sub = sub0
    p = float(puntuar_varios(modelo, [sub], a_semilla, device)[0])
    traza = {"puntuacion_inicial": p, "pasos": [], "coste_total": 0.0}
    coste, mulas, sig_mula = 0.0, [], -1

    for _ in range(cfg["max_pasos"]):
        if p < umbral:
            break
        accs = [a for a in candidatos(conocidas, vec.x_global.size(0), mulas, sig_mula, cfg, rng)
                if coste + a.coste <= cfg["presupuesto_max"] + 1e-9]
        if not accs:
            traza["fin"] = "sin presupuesto"
            break
        cache = {}
        subs = [aplicar(sub, a, origen_local, importe_usd, escalar, vec, x_mula, rng, cache,
                        defensa, origen_global) for a in accs]
        ps = puntuar_varios(modelo, subs, a_semilla, device)
        ganancia = (p - ps) / np.array([a.coste for a in accs])
        mejor = int(np.argmax(ganancia))
        if ganancia[mejor] <= 0:
            traza["fin"] = "ninguna acción baja la puntuación"
            break
        acc = accs[mejor]
        sub, p, coste = subs[mejor], float(ps[mejor]), coste + acc.coste
        if acc.mula_nueva:
            mulas.append(acc.cuenta)
            sig_mula -= 1
        traza["pasos"].append({"tipo": acc.tipo, "cuenta": acc.cuenta, "mula_nueva": acc.mula_nueva,
                               "importe_frac": acc.frac, "coste": acc.coste,
                               "coste_acumulado": coste, "puntuacion": p})

    traza["exito"] = p < umbral
    traza["coste_total"] = coste
    traza["puntuacion_final"] = p
    traza.setdefault("fin", "bajo el umbral" if p < umbral else "máximo de pasos")
    return traza
