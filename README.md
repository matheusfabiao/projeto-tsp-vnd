# Projeto TSP — VND (Variable Neighborhood Descent)

Implementação de uma meta-heurística para o **Problema do Caixeiro Viajante (TSP)**,
desenvolvida como Atividade A2 do Projeto Final da disciplina de **Estrutura de Dados
e Complexidade de Algoritmos** (UFPB — Centro de Informática).

A meta-heurística combina uma heurística de construção gulosa (Vizinho Mais Próximo)
com um **VND** que alterna entre as vizinhanças **2-opt** e **Or-opt**, reiniciando da
primeira vizinhança a cada melhora.

- **Autor:** Matheus Fabião Pereira
- **Professor:** Gilberto Farias
- **Relatório A1:** `../Relatorio_A1_TSP_Matheus.pdf`

---

## Resultados computacionais

Instâncias da [TSPLIB](http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/),
10 rodadas com sementes distintas por instância (cidade inicial aleatória).
Distâncias euclidianas arredondadas (convenção `EUC_2D` / `nint` da TSPLIB).

| Instância | n | Ótimo | Melhor encontrado | Gap (%) | Média (10 rodadas) | Tempo médio (s) |
|-----------|---:|------:|------------------:|--------:|-------------------:|----------------:|
| eil51     | 51  | 426    | 428    | 0,47 | 436,2    | 0,0804 |
| berlin52  | 52  | 7.542  | 7.542  | 0,00 | 7.869,2  | 0,0758 |
| st70      | 70  | 675    | 681    | 0,89 | 695,6    | 0,1643 |
| kroA100   | 100 | 21.282 | 21.389 | 0,50 | 21.748,7 | 0,3501 |

> O gap é calculado sobre o **melhor** custo encontrado: `gap% = (custo − ótimo) / ótimo × 100`.
> Em `berlin52` o VND alcança o ótimo global. As medições de tempo dependem do hardware.

### Melhor solução por instância

| berlin52 | eil51 |
|----------|-------|
| ![berlin52](resultados/figura_berlin52.png) | ![eil51](resultados/figura_eil51.png) |

| st70 | kroA100 |
|------|---------|
| ![st70](resultados/figura_st70.png) | ![kroA100](resultados/figura_kroA100.png) |

---

## Componentes da meta-heurística

### Representação da solução
Vetor de permutação `π = [π0, π1, …, πn−1]`, em que cada elemento é o índice de uma
cidade. A rota percorre as cidades nessa ordem e retorna à origem. O custo é a soma
das distâncias entre cidades consecutivas, fechando o ciclo: `Σ d(π[i], π[(i+1) mod n])`.
Implementação em `src/tsp.py`.

### Heurística de construção — Vizinho Mais Próximo
Algoritmo guloso O(n²): a partir de uma cidade inicial, a cada passo desloca-se para a
cidade não visitada mais próxima. Implementação em `src/construcao.py`.

### Movimentos de vizinhança
- **2-opt** — remove dois arcos e reconecta o segmento intermediário invertido.
  Delta de custo em O(1) por movimento; varredura em O(n²).
- **Or-opt** — remove um segmento contíguo de `k = 1, 2, 3` cidades e o reinsere na
  melhor posição (com ou sem inversão). Complementa o 2-opt.

Implementações em `src/vizinhancas.py`.

### VND (Variable Neighborhood Descent)
Percorre as vizinhanças na ordem `[2-opt, Or-opt]`. A cada melhora, **reinicia** em
`k = 0`; termina quando nenhuma vizinhança melhora a solução (ótimo local em todas as
vizinhanças). Implementação em `src/vnd.py`.

---

## Estrutura do repositório

```
projeto-tsp-vnd/
├── README.md
├── requirements.txt
├── src/
│   ├── tsp.py            # leitura TSPLIB, representação, função objetivo
│   ├── construcao.py     # heurística do vizinho mais próximo
│   ├── vizinhancas.py    # buscas locais 2-opt e Or-opt
│   ├── vnd.py            # algoritmo VND
│   ├── visualizacao.py   # plot da rota (PNG)
│   └── main.py           # CLI (resolver / experimento)
├── instancias/
│   ├── eil51.tsp  berlin52.tsp  st70.tsp  kroA100.tsp
└── resultados/
    ├── resultados.csv
    └── figura_*.png
```

---

## Como executar

Requer Python 3.10+.

```bash
pip install -r requirements.txt

# Resolver uma instância e gerar a figura da rota
python src/main.py resolver instancias/berlin52.tsp --semente 0 --figura

# Executar o experimento completo (10 sementes por instância) e gerar o CSV
python src/main.py experimento --rodadas 10
```

A saída do experimento é gravada em `resultados/resultados.csv` e as figuras das
melhores rotas em `resultados/figura_<instancia>.png`.

---

## Referências
- Reinelt, G. (1991). *TSPLIB — A Traveling Salesman Problem Library.* ORSA Journal on Computing, 3(4), 376–384.
- Hansen, P., & Mladenović, N. (2001). *Variable neighborhood search: Principles and applications.* EJOR, 130(3), 449–467.
- Lin, S. (1965). *Computer solutions of the traveling salesman problem.* Bell System Technical Journal, 44(10), 2245–2269.
- Or, I. (1976). *Traveling Salesman-Type Combinatorial Problems and Their Relation to the Logistics of Regional Blood Banking.* PhD thesis, Northwestern University.
