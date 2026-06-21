"""
visualizacao.py — Geração da representação visual da solução do TSP.

Plota as cidades em suas coordenadas e desenha as arestas do ciclo hamiltoniano
na ordem da permutação, destacando a cidade de origem. O custo total é exibido
no título. Salva a figura como PNG.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tsp import TSPInstance, tour_cost


def plotar_rota(inst: TSPInstance, tour: list[int], caminho_saida: str,
                titulo_extra: str = "") -> None:
    coords = inst.coords
    custo = tour_cost(tour, inst.dist)

    ordem = list(tour) + [tour[0]]
    xs = [coords[c][0] for c in ordem]
    ys = [coords[c][1] for c in ordem]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(xs, ys, "-", color="#2b6cb0", lw=1.6, zorder=1)
    ax.scatter(coords[:, 0], coords[:, 1], s=120, color="#bee3f8",
               edgecolors="#2b6cb0", linewidths=1.5, zorder=2)
    # origem destacada
    ax.scatter([coords[tour[0]][0]], [coords[tour[0]][1]], s=200,
               color="#feb2b2", edgecolors="#c53030", linewidths=2, zorder=3)

    titulo = f"{inst.name} (n={inst.n}) — custo = {custo}"
    if titulo_extra:
        titulo += f"\n{titulo_extra}"
    ax.set_title(titulo, fontsize=12, fontweight="bold")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=150, bbox_inches="tight")
    plt.close(fig)
