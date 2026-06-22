"""
Interface de linha de comando para o TSP via VND.

Exemplos de uso:
    # Resolver uma instância com uma semente e gerar a figura da rota
    python src/main.py resolver instancias/berlin52.tsp --semente 0 --figura

    # Executar o experimento completo (10 sementes por instância) e gerar CSV
    python src/main.py experimento --rodadas 10
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import statistics
import time

from construction import nearest_neighbor
from tsp import TSPInstance, gap_percent, is_valid_tour, tour_cost
from visualization import plot_route
from vnd import vnd

OPTIMA = {
    'eil51': 426,
    'berlin52': 7542,
    'st70': 675,
    'kroA100': 21282,
}

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTANCES_DIR = os.path.join(ROOT, 'instancias')
RESULTS_DIR = os.path.join(ROOT, 'resultados')

DEFAULT_INSTANCES = ['eil51.tsp', 'berlin52.tsp', 'st70.tsp', 'kroA100.tsp']


def _solve_one(inst: TSPInstance, seed: int) -> tuple[list[int], int, float]:
    """Resolve uma instância com uma semente; retorna (tour, custo, tempo_s)."""
    random.seed(seed)
    start_city = random.randrange(inst.n)
    t0 = time.perf_counter()
    initial_tour = nearest_neighbor(inst.dist, start=start_city)
    tour, cost = vnd(initial_tour, inst.dist)
    elapsed = time.perf_counter() - t0
    assert is_valid_tour(tour, inst.n), 'Tour inválido gerado pelo VND!'
    return tour, cost, elapsed


def cmd_solve(args: argparse.Namespace) -> None:
    """Comando 'resolver': executa VND em uma instância com uma semente.

    Exibe custo inicial, custo após VND, gap e opcionalmente gera a figura.
    """
    inst = TSPInstance.from_file(args.instancia)
    tour, cost, elapsed = _solve_one(inst, args.semente)
    initial_tour = nearest_neighbor(inst.dist, start=0)
    initial_cost = tour_cost(initial_tour, inst.dist)

    print(f'Instância......: {inst.name} (n={inst.n})')
    print(f'Custo inicial..: {initial_cost}  (Vizinho Mais Próximo)')
    print(f'Custo VND......: {cost}')
    print(f'Tempo..........: {elapsed:.4f} s')
    optimum = OPTIMA.get(inst.name)
    if optimum:
        print(
            f'Ótimo conhecido: {optimum}  | gap = {gap_percent(cost, optimum):.2f}%'
        )

    if args.figura:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        output_path = os.path.join(RESULTS_DIR, f'figura_{inst.name}.png')
        extra_title = ''
        if optimum:
            extra_title = (
                f'gap = {gap_percent(cost, optimum):.2f}% (ótimo {optimum})'
            )
        plot_route(inst, tour, output_path, extra_title=extra_title)
        print(f'Figura salva...: {output_path}')


def cmd_experiment(args: argparse.Namespace) -> None:
    """Comando 'experimento': executa múltiplas rodadas por instância.

    Para cada instância, roda `rodadas` sementes, registra estatísticas
    (melhor, média, gap, tempo) e salva resultados em CSV e figuras.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    targets = args.instancias or DEFAULT_INSTANCES
    rows = []

    print(
        f"{'Instância':<12}{'n':>5}{'Ótimo':>9}{'Melhor':>9}"
        f"{'Gap%':>8}{'Média':>10}{'Tempo méd(s)':>14}"
    )
    print('-' * 67)

    for filename in targets:
        path = (
            filename
            if os.path.isabs(filename)
            else os.path.join(INSTANCES_DIR, filename)
        )
        inst = TSPInstance.from_file(path)
        optimum = OPTIMA.get(inst.name)

        costs, times = [], []
        best_tour, best_cost = None, None
        for seed in range(args.rodadas):
            tour, cost, elapsed = _solve_one(inst, seed)
            costs.append(cost)
            times.append(elapsed)
            if best_cost is None or cost < best_cost:
                best_cost, best_tour = cost, tour

        avg_cost = statistics.mean(costs)
        avg_time = statistics.mean(times)
        gap = gap_percent(best_cost, optimum) if optimum else float('nan')

        print(
            f'{inst.name:<12}{inst.n:>5}{(optimum or 0):>9}{best_cost:>9}'
            f'{gap:>8.2f}{avg_cost:>10.1f}{avg_time:>14.4f}'
        )

        rows.append(
            {
                'instancia': inst.name,
                'n': inst.n,
                'otimo': optimum,
                'melhor_custo': best_cost,
                'media_custo': round(avg_cost, 2),
                'gap_percent': round(gap, 2) if optimum else '',
                'tempo_medio_s': round(avg_time, 4),
                'rodadas': args.rodadas,
            }
        )

        output_path = os.path.join(RESULTS_DIR, f'figura_{inst.name}.png')
        extra_title = f'gap = {gap:.2f}% (ótimo {optimum})' if optimum else ''
        plot_route(inst, best_tour, output_path, extra_title=extra_title)

    csv_path = os.path.join(RESULTS_DIR, 'resultados.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print('-' * 67)
    print(f'CSV salvo em: {csv_path}')


def build_parser() -> argparse.ArgumentParser:
    """Constrói o parser de argumentos da CLI com subcomandos 'resolver' e 'experimento'."""
    parser = argparse.ArgumentParser(
        description='TSP via Variable Neighborhood Descent (VND).'
    )
    sub = parser.add_subparsers(dest='command', required=True)

    solve_parser = sub.add_parser(
        'resolver', help='Resolve uma única instância.'
    )
    solve_parser.add_argument('instancia', help='Caminho do arquivo .tsp')
    solve_parser.add_argument(
        '--semente', type=int, default=0, help='Semente aleatória.'
    )
    solve_parser.add_argument(
        '--figura', action='store_true', help='Gera figura da rota.'
    )
    solve_parser.set_defaults(func=cmd_solve)

    exp_parser = sub.add_parser(
        'experimento', help='Executa o experimento completo.'
    )
    exp_parser.add_argument(
        '--rodadas',
        type=int,
        default=10,
        help='Número de sementes por instância (padrão: 10).',
    )
    exp_parser.add_argument(
        '--instancias',
        nargs='*',
        default=None,
        help='Lista de arquivos .tsp (padrão: as 4 da TSPLIB).',
    )
    exp_parser.set_defaults(func=cmd_experiment)

    return parser


def main() -> None:
    """Ponto de entrada da CLI: parseia argumentos e executa o comando."""
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
