"""
Variable Neighborhood Descent (VND).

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

from neighborhoods import NEIGHBORHOODS
from tsp import tour_cost

LocalSearch = Callable[[list[int], np.ndarray], list[int]]


def vnd(
    initial_tour: list[int],
    dist: np.ndarray,
    neighborhoods: list[tuple[str, LocalSearch]] | None = None,
) -> tuple[list[int], int]:
    """Aplica o VND a partir de uma solução inicial.

    Returns:
        (melhor_tour, melhor_custo)
    """
    if neighborhoods is None:
        neighborhoods = NEIGHBORHOODS

    s = list(initial_tour)
    f_s = tour_cost(s, dist)

    k = 0
    while k < len(neighborhoods):
        _, local_search = neighborhoods[k]
        s_prime = local_search(s, dist)
        f_prime = tour_cost(s_prime, dist)
        if f_prime < f_s:
            s, f_s = s_prime, f_prime
            k = 0
        else:
            k += 1

    return s, f_s
