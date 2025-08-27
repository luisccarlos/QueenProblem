import random
import time
import numpy as np

# ------------------------
# Parâmetros do problema
# ------------------------
NUM_RAINHAS = 8
BITS_POR_RAINHA = 3
TAMANHO_INDIVIDUO = NUM_RAINHAS * BITS_POR_RAINHA
TAMANHO_POP = 20
TAXA_CROSSOVER = 0.8
TAXA_MUTACAO = 0.03
NUM_GERACOES = 1000

# ------------------------
# Funções básicas do GA
# ------------------------
def gerar_individuo():
    return [random.randint(0, 1) for _ in range(TAMANHO_INDIVIDUO)]

def decodificar(individuo):
    genes = []
    for i in range(0, TAMANHO_INDIVIDUO, BITS_POR_RAINHA):
        bloco = individuo[i:i+BITS_POR_RAINHA]
        valor = int(''.join(str(b) for b in bloco), 2) % NUM_RAINHAS
        genes.append(valor)
    return genes

def fitness(individuo):
    posicoes = decodificar(individuo)
    conflitos = 0
    for i in range(NUM_RAINHAS):
        for j in range(i+1, NUM_RAINHAS):
            if posicoes[i] == posicoes[j]:
                conflitos += 1
            if abs(posicoes[i] - posicoes[j]) == abs(i - j):
                conflitos += 1
    return -conflitos

def selecionar_por_roleta(populacao, fitnesses):
    min_fit = min(fitnesses)
    soma_fitness = sum([f - min_fit + 1 for f in fitnesses])
    pick = random.uniform(0, soma_fitness)
    atual = 0
    for ind, f in zip(populacao, fitnesses):
        ajustado = f - min_fit + 1
        atual += ajustado
        if atual > pick:
            return ind.copy()
    return populacao[-1].copy()

def cruzamento_ponto_unico(pai1, pai2):
    ponto = random.randint(1, TAMANHO_INDIVIDUO - 1)
    filho1 = pai1[:ponto] + pai2[ponto:]
    filho2 = pai2[:ponto] + pai1[ponto:]
    return filho1, filho2

def mutacao(individuo):
    for i in range(TAMANHO_INDIVIDUO):
        if random.random() < TAXA_MUTACAO:
            individuo[i] = 1 - individuo[i]

# --------------------------------------------------
# Algoritmo Genético que retorna gerações e solução
# --------------------------------------------------
def algoritmo_genetico():
    populacao = [gerar_individuo() for _ in range(TAMANHO_POP)]
    for geracao in range(NUM_GERACOES):
        fitnesses = [fitness(ind) for ind in populacao]
        melhor_fitness = max(fitnesses)
        if melhor_fitness == 0:
            melhor_indice = fitnesses.index(melhor_fitness)
            return geracao + 1, decodificar(populacao[melhor_indice])
        melhor_indice = fitnesses.index(melhor_fitness)
        nova_populacao = [populacao[melhor_indice].copy()]
        while len(nova_populacao) < TAMANHO_POP:
            pai1 = selecionar_por_roleta(populacao, fitnesses)
            pai2 = selecionar_por_roleta(populacao, fitnesses)
            if random.random() < TAXA_CROSSOVER:
                filho1, filho2 = cruzamento_ponto_unico(pai1, pai2)
            else:
                filho1, filho2 = pai1.copy(), pai2.copy()
            mutacao(filho1)
            mutacao(filho2)
            nova_populacao.append(filho1)
            if len(nova_populacao) < TAMANHO_POP:
                nova_populacao.append(filho2)
        populacao = nova_populacao
    # Se não encontrou solução ótima:
    return NUM_GERACOES, None

# --------------------------------------------------
# EXECUÇÃO 50 VEZES
# --------------------------------------------------
num_execucoes = 50
iteracoes_resultados = []
tempos_resultados = []
todas_solucoes_encontradas = []

for i in range(num_execucoes):
    start = time.time()
    iteracoes, solucao = algoritmo_genetico()
    end = time.time()

    tempo_execucao = end - start

    iteracoes_resultados.append(iteracoes)
    tempos_resultados.append(tempo_execucao)

    if solucao is not None:
        todas_solucoes_encontradas.append(tuple(solucao))

    print(f"Execução {i+1}: Iterações = {iteracoes}, Tempo = {tempo_execucao:.4f}s, Solução = {solucao}")

# --------------------------------------------------
# Estatísticas (a)
# --------------------------------------------------
media_iter = np.mean(iteracoes_resultados)
std_iter = np.std(iteracoes_resultados)
media_tempo = np.mean(tempos_resultados)
std_tempo = np.std(tempos_resultados)

print("\n================ RESULTADO (a) ====================")
print(f"Média de iterações: {media_iter:.2f}")
print(f"Desvio padrão de iterações: {std_iter:.2f}")
print(f"Média de tempo (s): {media_tempo:.4f}")
print(f"Desvio padrão de tempo (s): {std_tempo:.4f}")

# --------------------------------------------------
# Cinco melhores soluções distintas (b)
# --------------------------------------------------
solucoes_distintas = list(set(todas_solucoes_encontradas))
solucoes_distintas.sort()  # só para apresentar em ordem

print("\n================ RESULTADO (b) ====================")
print(f"Número de soluções distintas encontradas: {len(solucoes_distintas)}")
print("\nCinco melhores soluções distintas encontradas:")
for i, sol in enumerate(solucoes_distintas[:5]):
    print(f"{i+1}: {sol}")
