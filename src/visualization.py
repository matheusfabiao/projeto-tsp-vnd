"""
Geração da representação visual da solução do TSP.

Plota as cidades em suas coordenadas e desenha as arestas do ciclo hamiltoniano
na ordem da permutação, destacando a cidade de origem. O custo total é exibido
no título. Salva a figura como PNG.
"""
from __future__ import annotations

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tsp import TSPInstance, tour_cost


def plot_route(
    inst: TSPInstance, tour: list[int], output_path: str, extra_title: str = ''
) -> None:
    """Plota o tour sobre as coordenadas da instância e salva como PNG.

    Args:
        inst: instância TSP com coordenadas.
        tour: permutação das cidades (índices).
        output_path: caminho para salvar a figura.
        extra_title: texto adicional exibido no título (opcional).
    """
    coords = inst.coords
    cost = tour_cost(tour, inst.dist)

    order = list(tour) + [tour[0]]
    xs = [coords[c][0] for c in order]
    ys = [coords[c][1] for c in order]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(xs, ys, '-', color='#2b6cb0', lw=1.6, zorder=1)
    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        s=120,
        color='#bee3f8',
        edgecolors='#2b6cb0',
        linewidths=1.5,
        zorder=2,
    )
    ax.scatter(
        [coords[tour[0]][0]],
        [coords[tour[0]][1]],
        s=200,
        color='#feb2b2',
        edgecolors='#c53030',
        linewidths=2,
        zorder=3,
    )

    title = f'{inst.name} (n={inst.n}) — custo = {cost}'
    if extra_title:
        title += f'\n{extra_title}'
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
