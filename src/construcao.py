"""
construcao.py — Heurística de construção (Vizinho Mais Próximo).

Algoritmo guloso que constrói uma solução inicial viável em O(n^2):
partindo de uma cidade inicial, a cada passo desloca-se para a cidade ainda
não visitada mais próxima da cidade atual, até cobrir todas as cidades.
"""
from __future__ import annotations

import numpy as np


def vizinho_mais_proximo(dist: np.ndarray, inicio: int = 0) -> list[int]:
    """Constrói um tour pela heurística do vizinho mais próximo.

    Args:
        dist: matriz de distâncias (n x n).
        inicio: índice da cidade inicial.

    Returns:
        Lista de índices de cidades representando o tour.
    """
    n = dist.shape[0]
    visitada = np.zeros(n, dtype=bool)
    tour = [inicio]
    visitada[inicio] = True
    atual = inicio

    for _ in range(n - 1):
        # distâncias da cidade atual para todas as demais, ignorando visitadas
        d = dist[atual].astype(float).copy()
        d[visitada] = np.inf
        proxima = int(np.argmin(d))
        tour.append(proxima)
        visitada[proxima] = True
        atual = proxima

    return tour
