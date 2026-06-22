"""
Heurística de construção (Vizinho Mais Próximo).

Algoritmo guloso que constrói uma solução inicial viável em O(n^2):
partindo de uma cidade inicial, a cada passo desloca-se para a cidade ainda
não visitada mais próxima da cidade atual, até cobrir todas as cidades.
"""
from __future__ import annotations

import numpy as np


def nearest_neighbor(dist: np.ndarray, start: int = 0) -> list[int]:
    """Constrói um tour pela heurística do vizinho mais próximo.

    Args:
        dist: matriz de distâncias (n x n).
        start: índice da cidade inicial.

    Returns:
        Lista de índices de cidades representando o tour.
    """
    n = dist.shape[0]
    visited = np.zeros(n, dtype=bool)
    tour = [start]
    visited[start] = True
    current = start

    for _ in range(n - 1):
        d = dist[current].astype(float).copy()
        d[visited] = np.inf
        next_city = int(np.argmin(d))
        tour.append(next_city)
        visited[next_city] = True
        current = next_city

    return tour
