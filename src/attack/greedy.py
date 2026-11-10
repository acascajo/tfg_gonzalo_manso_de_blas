from dataclasses import dataclass, field
 
import numpy as np
import torch
from torch_geometric.data import Batch, Data
 
 
# ── El subgrafo de trabajo ────────────────────────────────────────────────────
 
@dataclass
class Subgrafo:
    """El trocito de grafo de una transacción, fijo, que el atacante va modificando."""
    x: torch.Tensor            # [N, 4]  perfiles
    edge_index: torch.Tensor   # [2, M]  posiciones locales
    edge_attr: torch.Tensor    # [M, 2]  importe escalado, sentido
    n_id: torch.Tensor         # [N]     id global de cada cuenta (mulas: negativos)
    semilla: torch.Tensor      # [2, 1]  posiciones locales de origen y destino
    cargados: frozenset        # posiciones de las cuentas que ya tienen dentro sus propios vecinos
 
    @classmethod
    def desde_lote(cls, batch):
        # Con 2 saltos, el cargador trae los vecinos de las semillas y de su primer salto;
        # las cuentas del segundo salto llegan sin los suyos (no hacían falta).
        cargados = frozenset(batch.edge_index[1].unique().tolist()) | \
            frozenset(batch.edge_label_index.view(-1).tolist())
        return cls(batch.x, batch.edge_index, batch.edge_attr, batch.n_id.clone(),
                   batch.edge_label_index.clone(), cargados)
 
    def a_data(self):
        return Data(x=self.x, edge_index=self.edge_index, edge_attr=self.edge_attr,
                    edge_label_index=self.semilla)
 
    def posicion(self, n_id):
        """Posición local de la cuenta n_id, o None si no está."""
        pos = (self.n_id == n_id).nonzero()
        return int(pos[0]) if len(pos) > 0 else None
 
 
@dataclass
class Vecindario:
    """Para añadir una cuenta que ya existe junto con sus propios vecinos (el 2.º salto).
 
    Guarda las aristas del grafo de la vista ordenadas por destino, para encontrar
    rápido quién "le habla" a cada cuenta.
    """
    fuente: torch.Tensor       # [2E]  origen de cada arista, ordenado por destino
    attr: torch.Tensor         # [2E, 2]
    ptr: torch.Tensor          # [Ntot + 1]  inicio de las aristas que llegan a cada cuenta
    x_global: torch.Tensor     # [Ntot, 4]
    max_vecinos: int = 100
 
    @classmethod
    def desde_vista(cls, grafo_vista, max_vecinos=100):
        ei, attr = grafo_vista.edge_index, grafo_vista.edge_attr
        orden = torch.argsort(ei[1], stable=True)
        cuenta = torch.bincount(ei[1], minlength=grafo_vista.num_nodes)
        ptr = torch.zeros(grafo_vista.num_nodes + 1, dtype=torch.long)
        ptr[1:] = torch.cumsum(cuenta, 0)
        return cls(ei[0, orden], attr[orden], ptr, grafo_vista.x, max_vecinos)
 
    def entrantes(self, d, rng):
        """Hasta max_vecinos aristas que llegan a la cuenta d: (fuentes [K], attr [K, 2])."""
        ini, fin = int(self.ptr[d]), int(self.ptr[d + 1])
        idx = np.arange(ini, fin)
        if len(idx) > self.max_vecinos:
            idx = np.sort(rng.choice(idx, self.max_vecinos, replace=False))
        idx = torch.from_numpy(idx)
        return self.fuente[idx], self.attr[idx]
 
 
# ── Acciones ──────────────────────────────────────────────────────────────────
 
@dataclass
class Accion:
    tipo: str          # paga_conocida | paga_ajena | paga_mula | recibe_de_mula
    cuenta: int        # id global de la otra cuenta; mulas: negativo
    frac: float        # importe, en fracción del importe escondido
    coste: float       # en fracción del importe escondido
    mula_nueva: bool = False
 
 
def con_cuenta(sub, n_id, vec, x_mula, rng):
    """Devuelve (subgrafo, posición) con la cuenta n_id dentro y con sus propios vecinos.
 
    - Mula nueva (n_id < 0): entra sin historial y sin vecinos.
    - Cuenta que no estaba: entra con su perfil y sus vecinos (hasta max_vecinos).
    - Cuenta que estaba en el segundo salto (sin sus vecinos): se le añaden sus vecinos,
      porque al recibir un pago del atacante pasa a estar a un salto.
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
    """Subgrafo con un pago de → a (posiciones locales) y su copia al revés (sentido 1)."""
    nuevas = torch.tensor([[de, a], [a, de]])
    attr = torch.tensor([[importe_esc, 0.0], [importe_esc, 1.0]], dtype=sub.edge_attr.dtype)
    return Subgrafo(sub.x, torch.cat([sub.edge_index, nuevas], dim=1),
                    torch.cat([sub.edge_attr, attr]), sub.n_id, sub.semilla, sub.cargados)
 
 
def aplicar(sub, acc, origen_local, importe_usd, escalar, vec, x_mula, rng, cache):
    """El subgrafo después de la acción. `cache` evita añadir la misma cuenta varias veces
    en un paso (y que cada importe vea una muestra distinta de sus vecinos)."""
    if acc.cuenta not in cache:
        cache[acc.cuenta] = con_cuenta(sub, acc.cuenta, vec, x_mula, rng)
    sub_c, otra = cache[acc.cuenta]
    esc = escalar(acc.frac * importe_usd)
    if acc.tipo == "recibe_de_mula":
        return con_pago(sub_c, otra, origen_local, esc)
    return con_pago(sub_c, origen_local, otra, esc)
 
 
def candidatos(conocidas, n_cuentas, mulas, sig_mula, cfg, rng):
    """Todas las acciones que se prueban en un paso."""
    c = cfg["coste"]
    alfa, beta, gamma = c["alfa"], c["beta"], c["gamma"]
    ajenas = rng.integers(n_cuentas, size=cfg["candidatos"]["ajenas"])
    out = []
    for frac in cfg["importes"]:
        for d in conocidas:
            out.append(Accion("paga_conocida", int(d), frac, alfa + gamma * frac))
        for d in ajenas:
            out.append(Accion("paga_ajena", int(d), frac, alfa + gamma * frac))
        for m in mulas:
            out.append(Accion("paga_mula", m, frac, alfa))
            out.append(Accion("recibe_de_mula", m, frac, alfa))
        if len(mulas) < cfg["candidatos"]["max_mulas"]:
            out.append(Accion("paga_mula", sig_mula, frac, alfa + beta, True))
            out.append(Accion("recibe_de_mula", sig_mula, frac, alfa + beta, True))
    return out
 
 
@torch.no_grad()
def puntuar_varios(modelo, subs, a_semilla, device, por_lote=128):
    """Probabilidad de la semilla en cada subgrafo de la lista, con pocos pasos por la GPU."""
    ps = []
    for i in range(0, len(subs), por_lote):
        lote = Batch.from_data_list([s.a_data() for s in subs[i:i + por_lote]]).to(device)
        a = a_semilla.to(device).repeat(lote.num_graphs, 1)                    # [C, 2]
        logits = modelo(lote.x, lote.edge_index, lote.edge_attr, lote.edge_label_index, a)
        ps.append(torch.sigmoid(logits).cpu())
    return torch.cat(ps).numpy()                                               # [C]
 
 
# ── El ataque a una transacción ───────────────────────────────────────────────
 
def atacar(modelo, sub0, a_semilla, umbral, conocidas, importe_usd, escalar,
           vec, x_mula, cfg, device, rng):
    """Greedy con coste. Devuelve la traza del caso (lo que necesita el visualizador)."""
    origen_local = int(sub0.semilla[0, 0])
    sub = sub0
    p = float(puntuar_varios(modelo, [sub], a_semilla, device)[0])
    traza = {"puntuacion_inicial": p, "pasos": [], "coste_total": 0.0}
    coste, mulas, sig_mula = 0.0, [], -1
    tope = cfg["presupuesto_max"]
 
    for _ in range(cfg["max_pasos"]):
        if p < umbral:
            break
        accs = [a for a in candidatos(conocidas, vec.x_global.size(0), mulas, sig_mula, cfg, rng)
                if coste + a.coste <= tope + 1e-9]
        if not accs:
            traza["fin"] = "sin presupuesto"
            break
        cache = {}
        subs = [aplicar(sub, a, origen_local, importe_usd, escalar, vec, x_mula, rng, cache) for a in accs]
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