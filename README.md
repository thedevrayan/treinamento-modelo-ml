# Classificador de Veracidade de Notícias — Fact-Checking com ML

Projeto desenvolvido para a disciplina de Sistemas de Informação.  
O objetivo é classificar automaticamente notícias e afirmações políticas brasileiras como **Verdadeiro** ou **Falso** usando técnicas de Aprendizado de Máquina.

---

## Sumário

1. [Visão Geral](#visão-geral)
2. [Preparação do Dataset](#preparação-do-dataset)
3. [Algoritmo Utilizado](#algoritmo-utilizado)
4. [Treinamento](#treinamento)
5. [Métricas de Avaliação](#métricas-de-avaliação)
6. [Resultados](#resultados)
7. [Como Usar](#como-usar)
8. [Estrutura de Arquivos](#estrutura-de-arquivos)
9. [Limitações e Próximos Passos](#limitações-e-próximos-passos)

---

## Visão Geral

O modelo recebe uma frase ou manchete e retorna:
- **Verdadeiro** — afirmação factualmente correta e verificável
- **Falso** — desinformação, fake news ou afirmação sem fundamento

```
Entrada : "A urna eletrônica é usada no Brasil desde 1996"
Saída   : ✅ Verdadeiro (confiança: 96.6%)

Entrada : "Chips chineses foram encontrados nas urnas eletrônicas"
Saída   : ❌ Falso (confiança: 93.3%)
```

---

## Preparação do Dataset

### Fontes de dados

| Fonte | Descrição |
|---|---|
| **Google Fact Check Tools API** | Checagens de fatos realizadas por agências verificadoras (Aos Fatos, Lupa, Agência Brasil) |
| **Exemplos manuais** | ~210 exemplos criados e verificados pela equipe |

### Processo de limpeza e padronização

1. **Coleta via API** — biblioteca `factcheckexplorer` consultando 27 temas relacionados ao cenário político brasileiro (eleições, urnas, partidos, programas sociais, etc.)

2. **Padronização dos rótulos** — os veredictos originais da API vêm em texto livre (ex: "Enganoso", "Parcialmente falso", "Confirmado"). Foi aplicada uma função de mapeamento:

   | Palavras no veredicto original | Classe final |
   |---|---|
   | falso, enganoso, fake, mentira, manipulado, distorcido... | `Falso` |
   | verdade, confirmado, comprovado, correto, procedente... | `Verdadeiro` |
   | Ambíguo / não identificado | `Descartar` |

3. **Enriquecimento manual** — como a API retornou predominantemente fake news (desequilíbrio severo), foram adicionados manualmente:
   - **110 exemplos verdadeiros** — fatos sobre instituições, eleições, história, economia e saúde pública do Brasil
   - **100 exemplos falsos** — fake news sobre fraude eleitoral, golpe militar, teorias conspiratórias e absurdos verificáveis

4. **Balanceamento** — o dataset final foi mantido com proporção de ~1,3:1 (Verdadeiro:Falso) para reduzir o viés do modelo em favor da classe majoritária

### Distribuição final

```
Verdadeiro    119
Falso          87
Total         206
```

---

## Algoritmo Utilizado

### Support Vector Machine (SVM) com calibração de probabilidade

Após comparar 5 configurações via Cross-Validation estratificado de 5 folds, o **SVM Linear com C=1** obteve o melhor F1 macro médio.

#### Por que SVM para texto?

- Funciona muito bem em espaços de alta dimensionalidade (vetores TF-IDF com 8.000+ features)
- Encontra a fronteira de decisão com **maior margem** entre as classes, sendo robusto a overfitting
- Eficiente mesmo com datasets de tamanho médio

#### Por que não outros algoritmos?

| Algoritmo | Motivo de não escolher |
|---|---|
| Naive Bayes | Assume independência entre palavras — ignora contexto dos bigramas |
| Random Forest | Lento e menos eficiente em dados esparsos de texto |
| Logistic Regression | Bom desempenho, mas SVM teve F1 macro ligeiramente superior no CV |
| Transformers (BERT) | Excelente, mas requer GPU e muito mais dados — fora do escopo do projeto |

### Vetorização — TF-IDF com word + char n-grams

O texto é convertido em vetor numérico usando **dois vetorizadores combinados**:

```
FeatureUnion([
    word TF-IDF  → (1,3)-gramas de palavras  → 10.000 features
    char TF-IDF  → (3,5)-gramas de caracteres →  5.000 features
])
```

- **Word n-grams** capturam expressões como "fraude eleitoral", "urna eletrônica", "documento secreto"
- **Char n-grams** detectam palavras inventadas, estrangeiras ou absurdas como "extraterrestres", "telepatas", "dimensional"
- **sublinear_tf=True** — atenua o peso de palavras muito frequentes, melhorando a generalização

---

## Treinamento

### Pipeline completo

```
Dataset (206 amostras)
        │
        ├── 80% Treino (164 amostras)
        │       ├── 80% Treino efetivo (131 amostras) ─── Cross-Validation 5-fold
        │       └── 20% Validação (33 amostras) ────────── Busca de threshold
        │
        └── 20% Teste (42 amostras) ─────────────────────── Avaliação final
```

### Etapas do treinamento

1. **Vetorização** — TF-IDF word + char aplicado sobre os dados de treino (`fit_transform`)
2. **Seleção de modelo** — 5 candidatos avaliados por Cross-Validation estratificado (5-fold) usando F1 macro como métrica de seleção
3. **Busca de threshold** — o limiar de decisão padrão (0.50) foi substituído pelo threshold ótimo encontrado no conjunto de validação, variando de 0.20 a 0.60 em passos de 0.05
4. **Treino final** — modelo escolhido retreinado com 100% dos dados de treino (treino efetivo + validação)
5. **Avaliação** — métricas calculadas no conjunto de teste, que o modelo nunca viu

### Comparação dos modelos no Cross-Validation

| Modelo | F1 macro (média) | F1 macro (desvio) |
|---|---|---|
| LR C=1 | 0.8408 | ±0.0392 |
| LR C=5 | 0.8317 | ±0.0436 |
| LR C=10 | 0.8317 | ±0.0436 |
| **SVM C=1** | **0.8582** | **±0.0616** |
| SVM C=5 | 0.8579 | ±0.0620 |

**Threshold escolhido: 0.45** (maximiza F1 macro no conjunto de validação)

---

## Métricas de Avaliação

### Definições

| Métrica | Fórmula | O que mede |
|---|---|---|
| **Accuracy** | (VP + VN) / Total | % de classificações corretas no geral |
| **Precision** | VP / (VP + FP) | Das previstas como Verdadeiro, quantas realmente eram |
| **Recall** | VP / (VP + FN) | Das que eram Verdadeiro, quantas o modelo identificou |
| **F1-score** | 2 × (P × R) / (P + R) | Média harmônica entre Precision e Recall |
| **F1 macro** | Média do F1 das duas classes | Avalia desempenho equilibrado entre as classes |

> **Por que usar F1 e não só Accuracy?**  
> Em datasets desbalanceados, um modelo pode acertar 80% simplesmente chutando sempre a classe majoritária. O F1-score penaliza esse comportamento, sendo mais honesto com o desempenho real.

---

## Resultados

### Métricas no conjunto de teste (42 amostras)

| Classe | Precision | Recall | F1-score | Suporte |
|---|---|---|---|---|
| Falso | 1.00 | 0.94 | 0.97 | 18 |
| Verdadeiro | 0.96 | 1.00 | 0.98 | 24 |
| **macro avg** | **0.98** | **0.97** | **0.98** | 42 |

**Acurácia final: 97.6%**

### Matriz de Confusão

```
                   Previsto Verdadeiro  Previsto Falso
Real Verdadeiro              24               0
Real Falso                    1              17
```

- **24 Verdadeiros** identificados corretamente
- **17 Falsos** identificados corretamente
- **1 Falso** classificado como Verdadeiro (único erro)
- **0 Verdadeiros** classificados como Falso

### Testes com frases novas

| Frase | Esperado | Resultado | Confiança |
|---|---|---|---|
| "A urna eletrônica é usada no Brasil desde 1996" | ✅ | ✅ Verdadeiro | 96.6% |
| "Lula tomou posse em 1 de janeiro de 2023" | ✅ | ✅ Verdadeiro | 81.7% |
| "O Brasil sediou a Copa do Mundo de 2014" | ✅ | ✅ Verdadeiro | 97.4% |
| "TSE admitiu em documento secreto que houve fraude" | ❌ | ❌ Falso | 98.2% |
| "Chips chineses foram encontrados nas urnas" | ❌ | ❌ Falso | 93.3% |
| "Aliens pousaram no Palácio do Planalto" | ❌ | ❌ Falso | 93.7% |

---

## Como Usar

### Requisitos

```bash
pip install scikit-learn joblib pandas numpy
```

### Classificar uma frase

```python
import joblib
import numpy as np

# Carregar modelo salvo
vectorizer  = joblib.load('vetorizador.joblib')
modelo      = joblib.load('modelo_factcheck.joblib')
threshold   = joblib.load('threshold.joblib')
classes     = joblib.load('classes.joblib')

def classificar(frase):
    idx_v     = classes.index('Verdadeiro')
    X         = vectorizer.transform([frase])
    prob      = modelo.predict_proba(X)[0]
    conf_v    = prob[idx_v]
    resultado = 'Verdadeiro' if conf_v >= threshold else 'Falso'
    print(f"Resultado : {resultado}")
    print(f"Confiança : Verdadeiro {conf_v:.1%} | Falso {1-conf_v:.1%}")

classificar("Lula tomou posse em 1 de janeiro de 2023")
```

### Executar o notebook completo

Execute os blocos **na ordem**:

```
Bloco 1 → Instala dependências
Bloco 2 → Coleta dados da API (opcional)
Bloco 3 → Define exemplos manuais
Bloco 4 → Treina e avalia o modelo
Bloco 5 → Salva arquivos e testa
```

---

## Estrutura de Arquivos

```
projeto/
├── treinamento_modelo_ml_melhorado.ipynb  # Notebook principal
├── README.md                              # Este arquivo
├── dataset_eleicoes_final.csv             # Dataset coletado da API
├── modelo_factcheck.joblib                # Modelo SVM treinado
├── vetorizador.joblib                     # TF-IDF word + char n-grams
├── threshold.joblib                       # Threshold ótimo (0.45)
└── classes.joblib                         # Ordem das classes ['Falso', 'Verdadeiro']
```

---

## Limitações e Próximos Passos

### Limitações atuais

- **Dataset pequeno** — 206 exemplos é suficiente para demonstração, mas pouco para produção
- **Domínio restrito** — o modelo foi treinado quase exclusivamente com o contexto político brasileiro de 2022-2023
- **Sem compreensão semântica** — TF-IDF conta palavras, não entende o significado das frases
- **Sensível ao vocabulário** — frases com palavras novas que não aparecem no treino terão baixa confiança

### Próximos passos sugeridos

| Melhoria | Impacto esperado |
|---|---|
| Aumentar dataset para 1.000+ exemplos | +5-10% de acurácia |
| Usar embeddings word2vec em português | +5-8% |
| Usar BERTimbau (BERT português) | +10-15%, entende contexto |
| Adicionar dados de outras APIs de fact-checking | Maior generalização |
| Validação com dados externos ao treino | Avaliação mais realista |

---

*Projeto acadêmico — Disciplina de Sistemas de Informação*
