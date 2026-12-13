"""Pruebas de src/defense/filtro.py con un grafo hecho a mano.

Transacciones (origen → destino, $, partición):
  0: 0→1  100  train  
  3: 0→1   10  test   
  4: 0→2   10  test  
  5: 0→3  500  test   
  6: 4→1    1  test   
"""
import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from scripts.verificar_ataque import insertar_ataque
from src.attack.greedy import Accion, Subgrafo, aplicar
from src.data.amlworld import vistas
from src.defense.filtro import Filtro


@pytest.fixture
def d():
    usd = np.array([100, 300, 50, 10, 10, 500, 1], dtype=np.float64)
    d = Data(x=torch.zeros(5, 4),
             edge_index=torch.tensor([[0, 0, 2, 0, 0, 0, 4], [1, 1, 3, 1, 2, 3, 1]]),
             edge_attr=torch.tensor(np.log1p(usd)[:, None], dtype=torch.float))
    d.edge_label = torch.tensor([0, 0, 0, 0, 1, 0, 0])
    d.edge_split = torch.tensor([0, 0, 0, 2, 2, 2, 2])
    d.edge_id = torch.arange(7)
    return d


@pytest.fixture
def f(d):
    return Filtro(d, {"mu_e": np.array([0.0]), "std_e": np.array([1.0])}, c=0.5)


def test_marcas(f):
    assert f.marcas.tolist() == [False, False, False, False, True, False, True]


def test_ignora_pago(f):
    assert f.ignora_pago(0, 2, 10.0)
    assert not f.ignora_pago(0, 1, 10.0)
    assert not f.ignora_pago(0, 2, 150.0)
    assert f.ignora_pago(0, -1, 10.0)
    assert f.ignora_pago(-1, 0, 10.0)


def test_filtrar_quita_las_dos_copias(d, f):
    te = vistas(d, inversas=True)["test"]
    g = f.filtrar(te)["data"]
    assert te["data"].edge_index.size(1) == 14
    assert g.edge_index.size(1) == 10
    assert not set(g.edge_id.tolist()) & {4, 6}
    assert g.x.size(0) == 5


def test_aplicar_neutraliza_el_pago_ignorado(f):
    sub = Subgrafo(x=torch.zeros(2, 4), edge_index=torch.tensor([[0], [1]]),
                   edge_attr=torch.zeros(1, 2), n_id=torch.tensor([0, 1]),
                   semilla=torch.tensor([[0], [1]]), cargados=frozenset({0, 1}))

    def pagar(frac):
        acc = Accion("paga_mula", -1, frac=frac, coste=0.11, mula_nueva=True)
        return aplicar(sub, acc, 0, 1000.0, float, None, torch.zeros(4), None, {},
                       defensa=f, origen_global=0)

    assert pagar(0.01) is sub
    assert pagar(0.5).edge_index.size(1) == 3


def test_insertar_ataque_con_defensa(d, f):
    G = f.filtrar(vistas(d, inversas=True)["test"])["data"]
    pasos = [{"tipo": "paga_ajena", "cuenta": 2, "importe_frac": 0.01},
             {"tipo": "paga_conocida", "cuenta": 1, "importe_frac": 0.01}]
    G2 = insertar_ataque(G, pasos, 0, 1000.0, float, torch.zeros(4), defensa=f)
    assert G2.edge_index.size(1) == G.edge_index.size(1) + 2
