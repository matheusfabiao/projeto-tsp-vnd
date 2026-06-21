"""
main.py — Interface de linha de comando para o TSP via VND.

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

from construcao import vizinho_mais_proximo
from tsp import TSPInstance, gap_percent, is_valid_tour, tour_cost
from vnd import vnd
from visualizacao import plotar_rota

# Ótimos conhecidos da TSPLIB para cálculo do gap.
OTIMOS = {
    "eil51": 426,
    "berlin52": 7542,
    "st70": 675,
    "kroA100": 21282,
}

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_INSTANCIAS = os.path.join(RAIZ, "instancias")
DIR_RESULTADOS = os.path.join(RAIZ, "resultados")

INSTANCIAS_PADRAO = ["eil51.tsp", "berlin52.tsp", "st70.tsp", "kroA100.tsp"]


def _resolver_uma(inst: TSPInstance, semente: int) -> tuple[list[int], int, float]:
    """Resolve uma instância com uma semente; retorna (tour, custo, tempo_s)."""
    random.seed(semente)
    inicio_cidade = random.randrange(inst.n)
    t0 = time.perf_counter()
    inicial = vizinho_mais_proximo(inst.dist, inicio=inicio_cidade)
    tour, custo = vnd(inicial, inst.dist)
    tempo = time.perf_counter() - t0
    assert is_valid_tour(tour, inst.n), "Tour inválido gerado pelo VND!"
    return tour, custo, tempo


def cmd_resolver(args: argparse.Namespace) -> None:
    inst = TSPInstance.from_file(args.instancia)
    tour, custo, tempo = _resolver_uma(inst, args.semente)
    inicial = vizinho_mais_proximo(inst.dist, inicio=0)
    custo_inicial = tour_cost(inicial, inst.dist)

    print(f"Instância......: {inst.name} (n={inst.n})")
    print(f"Custo inicial..: {custo_inicial}  (Vizinho Mais Próximo)")
    print(f"Custo VND......: {custo}")
    print(f"Tempo..........: {tempo:.4f} s")
    otimo = OTIMOS.get(inst.name)
    if otimo:
        print(f"Ótimo conhecido: {otimo}  | gap = {gap_percent(custo, otimo):.2f}%")

    if args.figura:
        os.makedirs(DIR_RESULTADOS, exist_ok=True)
        saida = os.path.join(DIR_RESULTADOS, f"figura_{inst.name}.png")
        extra = ""
        if otimo:
            extra = f"gap = {gap_percent(custo, otimo):.2f}% (ótimo {otimo})"
        plotar_rota(inst, tour, saida, titulo_extra=extra)
        print(f"Figura salva...: {saida}")


def cmd_experimento(args: argparse.Namespace) -> None:
    os.makedirs(DIR_RESULTADOS, exist_ok=True)
    alvos = args.instancias or INSTANCIAS_PADRAO
    linhas = []

    print(f"{'Instância':<12}{'n':>5}{'Ótimo':>9}{'Melhor':>9}"
          f"{'Gap%':>8}{'Média':>10}{'Tempo méd(s)':>14}")
    print("-" * 67)

    for nome_arq in alvos:
        caminho = nome_arq if os.path.isabs(nome_arq) else os.path.join(DIR_INSTANCIAS, nome_arq)
        inst = TSPInstance.from_file(caminho)
        otimo = OTIMOS.get(inst.name)

        custos, tempos = [], []
        melhor_tour, melhor_custo = None, None
        for semente in range(args.rodadas):
            tour, custo, tempo = _resolver_uma(inst, semente)
            custos.append(custo)
            tempos.append(tempo)
            if melhor_custo is None or custo < melhor_custo:
                melhor_custo, melhor_tour = custo, tour

        media_custo = statistics.mean(custos)
        tempo_medio = statistics.mean(tempos)
        gap = gap_percent(melhor_custo, otimo) if otimo else float("nan")

        print(f"{inst.name:<12}{inst.n:>5}{(otimo or 0):>9}{melhor_custo:>9}"
              f"{gap:>8.2f}{media_custo:>10.1f}{tempo_medio:>14.4f}")

        linhas.append({
            "instancia": inst.name,
            "n": inst.n,
            "otimo": otimo,
            "melhor_custo": melhor_custo,
            "media_custo": round(media_custo, 2),
            "gap_percent": round(gap, 2) if otimo else "",
            "tempo_medio_s": round(tempo_medio, 4),
            "rodadas": args.rodadas,
        })

        # figura da melhor solução
        saida = os.path.join(DIR_RESULTADOS, f"figura_{inst.name}.png")
        extra = f"gap = {gap:.2f}% (ótimo {otimo})" if otimo else ""
        plotar_rota(inst, melhor_tour, saida, titulo_extra=extra)

    csv_path = os.path.join(DIR_RESULTADOS, "resultados.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(linhas[0].keys()))
        writer.writeheader()
        writer.writerows(linhas)
    print("-" * 67)
    print(f"CSV salvo em: {csv_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TSP via Variable Neighborhood Descent (VND).")
    sub = parser.add_subparsers(dest="comando", required=True)

    p_res = sub.add_parser("resolver", help="Resolve uma única instância.")
    p_res.add_argument("instancia", help="Caminho do arquivo .tsp")
    p_res.add_argument("--semente", type=int, default=0, help="Semente aleatória.")
    p_res.add_argument("--figura", action="store_true", help="Gera figura da rota.")
    p_res.set_defaults(func=cmd_resolver)

    p_exp = sub.add_parser("experimento", help="Executa o experimento completo.")
    p_exp.add_argument("--rodadas", type=int, default=10,
                       help="Número de sementes por instância (padrão: 10).")
    p_exp.add_argument("--instancias", nargs="*", default=None,
                       help="Lista de arquivos .tsp (padrão: as 4 da TSPLIB).")
    p_exp.set_defaults(func=cmd_experimento)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
