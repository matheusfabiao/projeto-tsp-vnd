"""
Estruturas de vizinhança e buscas locais para o TSP.

Implementa duas vizinhanças distintas, usadas pelo VND:

  - 2-opt: remove dois arcos e reconecta o segmento intermediário invertido.
  - Or-opt: remove um segmento contíguo de k cidades (k=1,2,3) e o reinsere
            na melhor posição da rota.

Cada vizinhança é exposta como uma busca local de "melhora completa" (best
improvement por varredura, aplicada até atingir um ótimo local), recebendo e
retornando um tour. As avaliações usam delta de custo (O(1) por movimento)
para evitar recalcular o custo total a cada passo.
"""
from __future__ import annotations

import numpy as np


def local_search_2opt(tour: list[int], dist: np.ndarray) -> list[int]:
    """Busca local 2-opt até ótimo local (estratégia first-improvement por varredura).

    Para cada par de posições (i, j), avalia a inversão do segmento [i+1 .. j].
    O delta de custo da troca dos arcos (a,b) e (c,d) por (a,c) e (b,d) é:
        delta = d(a,c) + d(b,d) - d(a,b) - d(c,d)
    Aplica a inversão sempre que delta < 0.
    """
    t = list(tour)
    n = len(t)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            a, b = t[i], t[i + 1]
            for j in range(i + 2, n):
                c = t[j]
                d = t[(j + 1) % n]
                if i == 0 and (j + 1) % n == 0:
                    continue
                delta = dist[a, c] + dist[b, d] - dist[a, b] - dist[c, d]
                if delta < 0:
                    t[i + 1 : j + 1] = reversed(t[i + 1 : j + 1])
                    improved = True
                    b = t[i + 1]
    return t


def local_search_oropt(
    tour: list[int], dist: np.ndarray, max_size: int = 3
) -> list[int]:
    """Busca local Or-opt até ótimo local.

    Remove um segmento contíguo de tamanho k (1..max_size) e o reinsere na
    melhor posição encontrada, enquanto houver melhora. O delta considera a
    remoção do segmento (religando seus vizinhos) e a inserção entre dois
    vértices p e q.
    """
    t = list(tour)
    n = len(t)
    improved = True
    while improved:
        improved = False
        for k in range(1, max_size + 1):
            for i in range(n):
                if i + k > n:
                    continue
                seg = t[i : i + k]
                prev = t[(i - 1) % n]
                nxt = t[(i + k) % n]
                if prev == seg[-1] or nxt == seg[0]:
                    continue
                remove = (
                    dist[prev, seg[0]] + dist[seg[-1], nxt] - dist[prev, nxt]
                )

                remaining = t[:i] + t[i + k :]
                m = len(remaining)
                best_delta = -1e-9
                best_pos = -1
                best_rev = False
                for p in range(m):
                    u = remaining[p]
                    v = remaining[(p + 1) % m]
                    if u == prev and v == nxt:
                        continue
                    base = dist[u, v]
                    add = dist[u, seg[0]] + dist[seg[-1], v] - base
                    delta = add - remove
                    if delta < best_delta:
                        best_delta, best_pos, best_rev = delta, p, False
                    if k > 1:
                        add_r = dist[u, seg[-1]] + dist[seg[0], v] - base
                        delta_r = add_r - remove
                        if delta_r < best_delta:
                            best_delta, best_pos, best_rev = delta_r, p, True
                if best_pos >= 0:
                    s = list(reversed(seg)) if best_rev else seg
                    new_tour = (
                        remaining[: best_pos + 1]
                        + s
                        + remaining[best_pos + 1 :]
                    )
                    t = new_tour
                    improved = True
    return t


NEIGHBORHOODS = [
    ('2-opt', local_search_2opt),
    ('Or-opt', local_search_oropt),
]
