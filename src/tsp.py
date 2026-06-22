"""
Leitura de instâncias TSPLIB, representação da solução e função objetivo.

A representação de uma solução é um vetor de permutação (lista de inteiros),
onde cada elemento é o índice de uma cidade (0..n-1). A rota percorre as cidades
nessa ordem e retorna à origem, formando um ciclo hamiltoniano.

Distâncias EUC_2D seguem a convenção oficial da TSPLIB: arredondamento ao inteiro
mais próximo (nint), o que é necessário para comparar com os ótimos conhecidos.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class TSPInstance:
    """Instância do TSP carregada de um arquivo TSPLIB (EUC_2D)."""

    name: str
    n: int
    coords: np.ndarray          # shape (n, 2), float
    dist: np.ndarray            # shape (n, n), int (distâncias arredondadas)

    @classmethod
    def from_file(cls, path: str) -> 'TSPInstance':
        """Carrega uma instância TSPLIB (formato EUC_2D) de um arquivo.

        Args:
            path: caminho para o arquivo .tsp.

        Returns:
            TSPInstance com nome, coordenadas e matriz de distâncias.
        """
        name = ''
        dimension = 0
        edge_type = ''
        coords: list[tuple[float, float]] = []
        reading_nodes = False

        with open(path, 'r', encoding='utf-8') as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                upper = line.upper()
                if upper.startswith('EOF'):
                    break
                if reading_nodes:
                    parts = line.split()
                    # formato: <id> <x> <y>
                    _, x, y = parts[0], float(parts[1]), float(parts[2])
                    coords.append((x, y))
                    continue
                if ':' in line:
                    key, _, value = line.partition(':')
                    key, value = key.strip().upper(), value.strip()
                    if key == 'NAME':
                        name = value
                    elif key == 'DIMENSION':
                        dimension = int(value)
                    elif key == 'EDGE_WEIGHT_TYPE':
                        edge_type = value.upper()
                elif upper.startswith('NODE_COORD_SECTION'):
                    reading_nodes = True

        if edge_type and edge_type != 'EUC_2D':
            raise ValueError(
                f'Apenas instâncias EUC_2D são suportadas (recebido: {edge_type}).'
            )
        if dimension and dimension != len(coords):
            raise ValueError(
                f'DIMENSION={dimension} difere do número de coordenadas lidas={len(coords)}.'
            )

        arr = np.asarray(coords, dtype=float)
        dist = cls._build_distance_matrix(arr)
        return cls(
            name=name or 'instancia', n=len(coords), coords=arr, dist=dist
        )

    @staticmethod
    def _build_distance_matrix(coords: np.ndarray) -> np.ndarray:
        """Matriz de distâncias euclidianas arredondadas (convenção TSPLIB nint)."""
        diff = coords[:, None, :] - coords[None, :, :]
        raw = np.sqrt((diff**2).sum(axis=2))
        # nint da TSPLIB: int(x + 0.5)
        return np.floor(raw + 0.5).astype(np.int64)


def tour_cost(tour: list[int] | np.ndarray, dist: np.ndarray) -> int:
    """Custo total de um ciclo hamiltoniano (fecha o ciclo voltando à origem)."""
    t = np.asarray(tour)
    nxt = np.roll(t, -1)
    return int(dist[t, nxt].sum())


def is_valid_tour(tour: list[int] | np.ndarray, n: int) -> bool:
    """Verifica que o tour é uma permutação válida de 0..n-1 (sem repetições)."""
    t = list(tour)
    return len(t) == n and sorted(t) == list(range(n))


def gap_percent(cost: float, optimum: float) -> float:
    """Gap percentual em relação ao ótimo conhecido: (custo - ótimo) / ótimo * 100."""
    return (cost - optimum) / optimum * 100.0
