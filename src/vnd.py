"""
vnd.py — Variable Neighborhood Descent (VND).

Núcleo da meta-heurística. O VND explora as vizinhanças em ordem e, sempre que
uma delas melhora a solução, REINICIA da primeira vizinhança (k = 0). O laço
termina quando nenhuma vizinhança consegue melhorar a solução corrente, ou seja,
quando ela é um ótimo local em relação a todas as vizinhanças.

Pseudocódigo:
    k <- 0
    enquanto k < |N|:
        s' <- busca_local(s, N[k])
        se f(s') < f(s):
            s <- s'; k <- 0          # reinicia na primeira vizinhança
        senão:
            k <- k + 1
    retorna s
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from tsp import tour_cost
from vizinhancas import VIZINHANCAS

BuscaLocal = Callable[[list[int], np.ndarray], list[int]]


def vnd(
    tour_inicial: list[int],
    dist: np.ndarray,
    vizinhancas: list[tuple[str, BuscaLocal]] | None = None,
) -> tuple[list[int], int]:
    """Aplica o VND a partir de uma solução inicial.

    Returns:
        (melhor_tour, melhor_custo)
    """
    if vizinhancas is None:
        vizinhancas = VIZINHANCAS

    s = list(tour_inicial)
    f_s = tour_cost(s, dist)

    k = 0
    while k < len(vizinhancas):
        _, busca_local = vizinhancas[k]
        s_linha = busca_local(s, dist)
        f_linha = tour_cost(s_linha, dist)
        if f_linha < f_s:
            s, f_s = s_linha, f_linha
            k = 0  # reinicia na primeira vizinhança
        else:
            k += 1

    return s, f_s
