"""Ataque greedy con coste contra la GNN.
"""
import numpy as np
import torch
from torch_geometric.data import Batch, Data


def niveles(edge_index, semillas, n):
    """A cuántos saltos de la transacción está cada cuenta: 0 origen y destino, 1 sus vecinos, ...

    Se recorre como el muestreo de vecinos: de cada cuenta a las que le envían mensajes
    (las aristas que llegan a ella). Las cuentas a las que no se llega quedan con -1.
    """
    nivel = torch.full((n,), -1, dtype=torch.long)
    frontera = torch.unique(semillas)
    nivel[frontera] = 0
    salto = 0
    while len(frontera) > 0:
        salto += 1
        llegan = torch.isin(edge_index[1], frontera)
        nuevas = torch.unique(edge_index[0, llegan])
        nuevas = nuevas[nivel[nuevas] == -1]
        nivel[nuevas] = salto
        frontera = nuevas
    return nivel


class Subgrafo:
    """Subgrafo fijo de una transacción, que el atacante va modificando."""

    def __init__(self, x, edge_index, edge_attr, n_id, semilla, cargados=None, nivel=None, edge_id=None):
        self.x = x
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.n_id = n_id                # id global de cada cuenta; las mulas son negativas
        self.semilla = semilla          # posiciones locales de origen y destino
        # nivel[i]: en qué salto de la transacción se cargaron los vecinos de la cuenta i (0 = origen y destino).
        # Las cuentas que no están en el diccionario no tienen sus vecinos dentro.
        # `cargados` es la forma antigua (2 capas): un conjunto de cuentas con sus vecinos, que se toman a 1 salto.
        if nivel is None:
            nivel = {}
            for p in (cargados or ()):
                nivel[p] = 1
            for p in semilla.view(-1).tolist():
                nivel[p] = 0
        self.nivel = nivel
        # id de cada arista en la vista; -1 en las que añade el atacante, -2 si no se conoce
        if edge_id is None:
            edge_id = torch.full((edge_index.size(1),), -2, dtype=torch.long)
        self.edge_id = edge_id

    def a_data(self):
        return Data(x=self.x, edge_index=self.edge_index, edge_attr=self.edge_attr,
                    edge_label_index=self.semilla)

    def posicion(self, n_id):
        pos = (self.n_id == n_id).nonzero()
        return int(pos[0]) if len(pos) > 0 else None


def subgrafo_de_lote(batch):
    """El Subgrafo de un lote de LinkNeighborLoader con una sola transacción.

    El cargador muestrea los vecinos de cada cuenta una sola vez, en el salto en que la encuentra.
    Con L capas, las cuentas de los saltos 0 a L - 1 traen sus vecinos y las del salto L no.
    """
    n = batch.x.size(0)
    semillas = batch.edge_label_index.view(-1)
    nivel_lote = niveles(batch.edge_index, semillas, n)
    nivel = {}
    for p in torch.unique(torch.cat([batch.edge_index[1], semillas])).tolist():
        nivel[p] = int(nivel_lote[p])
    edge_id = batch.edge_id.clone() if "edge_id" in batch else None
    return Subgrafo(batch.x, batch.edge_index, batch.edge_attr, batch.n_id.clone(),
                    batch.edge_label_index.clone(), nivel=nivel, edge_id=edge_id)


class Vecindario:
    """Aristas de la vista ordenadas por destino, para saber quién paga a cada cuenta.

    num_vecinos son los del modelo, uno por capa (t10: [100, 100]; sin bucles: [100, 100, 10]).
    Una cuenta que queda a h saltos de la transacción se carga con num_vecinos[h] vecinos (-1: todos).
    Sin num_vecinos se toma el comportamiento de siempre: 2 capas con max_vecinos.
    """

    def __init__(self, grafo_vista, max_vecinos=100, num_vecinos=None):
        ei = grafo_vista.edge_index
        orden = torch.argsort(ei[1], stable=True)
        cuenta = torch.bincount(ei[1], minlength=grafo_vista.num_nodes)
        self.fuente = ei[0, orden]
        self.attr = grafo_vista.edge_attr[orden]
        if "edge_id" in grafo_vista:
            self.eid = grafo_vista.edge_id[orden]
        else:
            self.eid = torch.full((ei.size(1),), -2, dtype=torch.long)
        self.ptr = torch.zeros(grafo_vista.num_nodes + 1, dtype=torch.long)
        self.ptr[1:] = torch.cumsum(cuenta, 0)
        self.x_global = grafo_vista.x
        self.max_vecinos = max_vecinos
        if num_vecinos is None:
            num_vecinos = [max_vecinos, max_vecinos]
        self.num_vecinos = list(num_vecinos)
        self.capas = len(self.num_vecinos)

    def entrantes(self, d, rng, limite=None):
        """Hasta `limite` aristas que llegan a la cuenta d (por defecto max_vecinos; -1: todas)."""
        if limite is None:
            limite = self.max_vecinos
        idx = np.arange(int(self.ptr[d]), int(self.ptr[d + 1]))
        if limite >= 0 and len(idx) > limite:
            idx = np.sort(rng.choice(idx, limite, replace=False))
        idx = torch.from_numpy(idx)
        return self.fuente[idx], self.attr[idx], self.eid[idx]


class Accion:
    def __init__(self, tipo, cuenta, frac, coste, mula_nueva=False):
        self.tipo = tipo                # paga_conocida | paga_ajena | paga_mula | recibe_de_mula
        self.cuenta = cuenta
        self.frac = frac                # importe, en fracción de lo que se esconde
        self.coste = coste
        self.mula_nueva = mula_nueva


class Ampliacion:
    """Lo que se le va añadiendo a un subgrafo (cuentas y aristas); al final se convierte en un Subgrafo nuevo."""

    def __init__(self, sub):
        self.sub = sub
        self.x = [sub.x]
        self.n_id = sub.n_id.tolist()
        self.mapa = {}
        for i, v in enumerate(self.n_id):
            self.mapa[v] = i
        self.ei, self.ea, self.eid = [], [], []
        self.nivel = dict(sub.nivel)
        self.renovar = set()        # cuentas cuyas aristas de entrada anteriores se cambian por una muestra nueva

    def cuenta(self, n_id, x_nueva):
        """Posición de la cuenta n_id; si no está, la añade al final."""
        if n_id in self.mapa:
            return self.mapa[n_id]
        pos = len(self.n_id)
        self.n_id.append(n_id)
        self.x.append(x_nueva.view(1, -1))
        self.mapa[n_id] = pos
        return pos

    def cargar(self, pos, vec, rng):
        """Mete el vecindario de la cuenta pos como cuenta a 1 salto, y el de sus vecinos hasta el salto L - 1.

        Va por saltos (primero el 1, luego el 2, ...), así cada cuenta se carga en el salto más cercano.
        Si una cuenta ya tenía vecinos de un salto más lejano (con menos vecinos), se le cambian por
        una muestra nueva con el límite de su salto nuevo.
        """
        pendientes = [(pos, 1)]
        i = 0
        while i < len(pendientes):
            p, salto = pendientes[i]
            i += 1
            if self.nivel.get(p, vec.capas) <= salto:
                continue                            # ya tiene los vecinos de este salto o de uno más cercano
            if p in self.nivel:
                self.renovar.add(p)
            self.nivel[p] = salto
            fuentes, attr, eid = vec.entrantes(self.n_id[p], rng, vec.num_vecinos[salto])
            locales = []
            for f in fuentes.tolist():
                locales.append(self.cuenta(f, vec.x_global[f]))
            if len(locales) > 0:
                self.ei.append(torch.stack([torch.tensor(locales), torch.full((len(locales),), p)]))
                self.ea.append(attr.to(self.sub.edge_attr.dtype))
                self.eid.append(eid)
            if salto + 1 < vec.capas:
                for q in locales:
                    pendientes.append((q, salto + 1))

    def subgrafo(self):
        s = self.sub
        ei, ea, eid = s.edge_index, s.edge_attr, s.edge_id
        if self.renovar:
            # fuera las aristas de entrada antiguas de esas cuentas (las del atacante, edge_id -1, se quedan)
            antiguas = torch.isin(ei[1], torch.tensor(sorted(self.renovar))) & (eid != -1)
            quedan = torch.logical_not(antiguas)
            ei, ea, eid = ei[:, quedan], ea[quedan], eid[quedan]
        x = torch.cat(self.x) if len(self.x) > 1 else s.x
        return Subgrafo(x, torch.cat([ei] + self.ei, dim=1), torch.cat([ea] + self.ea), torch.tensor(self.n_id),
                        s.semilla, nivel=self.nivel, edge_id=torch.cat([eid] + self.eid))


def con_cuenta(sub, n_id, vec, x_mula, rng):
    """(subgrafo, posición) con la cuenta n_id dentro y con el vecindario que le toca a 1 salto.

    El atacante conecta la cuenta con el origen, así que pasa a estar a 1 salto de la transacción.
    Con L capas, el modelo mira lo que le llega a esa cuenta hasta L - 1 saltos, con los límites
    del modelo en cada salto. Ejemplo con [100, 100, 10]: hasta 100 cuentas que le pagan a ella
    y hasta 10 que les pagan a cada una de esas. Con t10 ([100, 100]), solo las 100 primeras.
    Una mula nueva entra con el perfil de una cuenta sin historial y sin vecinos.
    """
    pos = sub.posicion(n_id)
    if pos is not None and sub.nivel.get(pos, vec.capas) <= 1:
        return sub, pos                              # ya tiene su vecindario como cuenta a 1 salto o menos
    amp = Ampliacion(sub)
    if pos is None:
        pos = amp.cuenta(n_id, x_mula if n_id < 0 else vec.x_global[n_id])
    if n_id >= 0:
        amp.cargar(pos, vec, rng)
    else:
        amp.nivel[pos] = 1
    return amp.subgrafo(), pos


def con_pago(sub, de, a, importe_esc):
    """Subgrafo con un pago de → a y su copia al revés (edge_id -1: las pone el atacante)."""
    nuevas = torch.tensor([[de, a], [a, de]])
    attr = torch.tensor([[importe_esc, 0.0], [importe_esc, 1.0]], dtype=sub.edge_attr.dtype)
    return Subgrafo(sub.x, torch.cat([sub.edge_index, nuevas], dim=1), torch.cat([sub.edge_attr, attr]),
                    sub.n_id, sub.semilla, nivel=sub.nivel,
                    edge_id=torch.cat([sub.edge_id, torch.tensor([-1, -1])]))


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


def quitar_autopagos(accs, origen_global):
    """Quita las acciones que pagarían a la propia cuenta de origen (crearían un bucle)."""
    return [a for a in accs if a.cuenta != origen_global]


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
           vec, x_mula, cfg, device, rng, defensa=None, sin_bucles=False):
    """Ataca una transacción. Devuelve la traza del caso.

    Con sin_bucles=True (modelo entrenado sin bucles) el atacante no puede pagarse a sí mismo.
    """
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
        if sin_bucles:
            accs = quitar_autopagos(accs, origen_global)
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
