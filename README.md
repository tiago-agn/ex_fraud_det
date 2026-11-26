# Detecção de Fraude em Cartão de Crédito

Pipeline para detectar fraude em transações reais de cartão de crédito: carga dos dados, preparação pensada para o desbalanceamento, comparação de modelos, ajuste do limiar de decisão e explicação do modelo (importância das variáveis e SHAP).

A base é o [`creditcard.csv`](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv), lido direto da URL com `pd.read_csv`. O arquivo **não** fica neste repositório.

## Mapa do exercício no notebook

| Etapa do exercício | Onde está no notebook |
|---|---|
| Explore | Seção 1 |
| Prepare | Seção 2 |
| Treine | Seção 3 |
| Avalie | Seções 3 e 4 |
| Ajuste | Seção 5 |
| Explique | Seção 6 |

## 1. O problema e por que o desbalanceamento muda a forma de avaliar

Cada linha do arquivo .csv corresponde à uma transação: `Time` marca o momento, `Amount` o valor, `V1` a `V28` são variáveis transformadas por PCA (anonimizadas para proteger a privacidade) e `Class` é a resposta (`1` = fraude, `0` = normal) atribuída a cada transação.

A dificuldade central é o **desbalanceamento**: cerca de 99,8% das transações são normais e só 0,17% são fraude. Um modelo que responde "não é fraude" para tudo acerta quase sempre e não serve para nada, então **a acurácia engana**. A avaliação passa a olhar a classe de fraude:

| Métrica | Pergunta que responde |
|---|---|
| **Recall** | Das fraudes reais, quantas o modelo encontrou? |
| **Precisão** | Das transações marcadas como fraude, quantas eram mesmo fraude? |
| **F1** | Média harmônica entre precisão e recall. |

O **recall é a métrica principal**: deixar passar uma fraude (falso negativo) custa mais que um alarme falso (falso positivo). A precisão continua sendo acompanhada, porque cada alarme falso vira uma revisão manual ou um cartão bloqueado errôneamente. Entre as curvas, a de **precisão e recall** é a mais útil aqui: a curva ROC pode parecer ótima mesmo com muitos alarmes falsos, já que a taxa de falsos positivos é diluída pela enorme quantidade de transações normais.

## 2. Preparação dos dados

Num problema em que a fraude é rara, a preparação dos dados define a qualidade da avaliação tanto quanto a escolha do modelo. O objetivo desta fase é deixar a base pronta para o treino sem distorcer o resultado: as fraudes precisam estar bem representadas nos dois conjuntos e o conjunto de teste deve continuar sendo uma amostra "nunca vista" pelo modelo. Desta forma, seguimos a ordem proposta no enunciado do exercício:

- **Exploração:** formato da base, primeiras linhas e proporção das classes com `value_counts(normalize=True)`.
- **Valor da transação:** `np.log1p` em `Amount` para reduzir a assimetria; a coluna original é descartada.
- **Separação treino/teste:** 80/20 com `stratify=y`, mantendo a proporção de fraudes nos dois conjuntos (`random_state=42`).
- **Padronização:** o `StandardScaler` fica dentro do `Pipeline` de cada modelo, então é ajustado só no treino e nunca vê o teste.
- **Tratamento do desbalanceamento:**
  - Regressão Logística: baseline, sem tratamento;
  - Random Forest: `class_weight="balanced"`;
  - XGBoost: `scale_pos_weight` = negativos / positivos.

## 3. Comparação entre os modelos

Regressão Logística (baseline), Random Forest e XGBoost são comparados no conjunto de teste pelas métricas da **classe de fraude** (limiar padrão de 0,5), junto com o Random Forest ajustado em dois limiares menores (seção 4 abaixo). O notebook também imprime o relatório de classificação completo de cada modelo, semelhante ao mostrado abaixo:

### 3.1 Comparativo Geral (Classe: Fraude - `threshold = 0.5`)

| Modelo | Recall (Fraude) | Precision (Fraude) | F1-Score (Fraude) |
| :--- | :---: | :---: | :---: |
| **XGBoost** | **0.8367** | 0.8817 | **0.8586** |
| **Random Forest** | 0.7449 | **0.9605** | 0.8391 |
| **Logistic Regression** | 0.6531 | 0.8312 | 0.7314 |

---

### 3.2 Relatórios Detalhados por Modelo

#### 3.2.1. Logistic Regression

| Classe / Métrica | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Normal** | 0.9994 | 0.9998 | 0.9996 | 56.864 |
| **Fraud** | 0.8312 | 0.6531 | 0.7314 | 98 |
| **Accuracy** | — | — | **0.9992** | 56.962 |
| **Macro Avg** | 0.9153 | 0.8264 | 0.8655 | 56.962 |
| **Weighted Avg** | 0.9991 | 0.9992 | 0.9991 | 56.962 |

#### 3.2.2. Random Forest

| Classe / Métrica | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Normal** | 0.9996 | 0.9999 | 0.9998 | 56.864 |
| **Fraud** | 0.9605 | 0.7449 | 0.8391 | 98 |
| **Accuracy** | — | — | **0.9995** | 56.962 |
| **Macro Avg** | 0.9800 | 0.8724 | 0.9194 | 56.962 |
| **Weighted Avg** | 0.9995 | 0.9995 | 0.9995 | 56.962 |

#### 3.2.3. XGBoost

| Classe / Métrica | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Normal** | 0.9997 | 0.9998 | 0.9998 | 56.864 |
| **Fraud** | 0.8817 | 0.8367 | 0.8586 | 98 |
| **Accuracy** | — | — | **0.9995** | 56.962 |
| **Macro Avg** | 0.9407 | 0.9183 | 0.9292 | 56.962 |
| **Weighted Avg** | 0.9995 | 0.9995 | 0.9995 | 56.962 |

![Curva ROC](figures/roc_curve.png)

![Curva de precisão e recall](figures/precision_recall_curve.png)

## 4. Limiar de decisão escolhido e o que o SHAP mostrou

### Limiar de decisão (threshold)

Por padrão, um classificador marca uma transação como fraude quando a probabilidade prevista é de pelo menos 0,5. Baixar esse corte pega mais fraudes ao custo de mais alarmes falsos. Duas opções são avaliadas no Random Forest ajustado (`GridSearchCV` com `scoring="recall"`):

- **limiar fixo de 0,3**, conforme efetuado na video aula;
- **limiar escolhido automaticamente**, utilizando o algoritmo mostrado abaixo:
  1. gera probabilidades *out-of-fold* no treino (validação cruzada estratificada com 5 folds);
  2. avalia cada probabilidade distinta como candidata a limiar;
  3. pontua cada candidata com o **F-beta (beta = 2)**, que dá ao recall o dobro do peso da precisão;
  4. fica com o limiar de maior F-beta (em empate, o maior limiar);
  5. congela o valor e o avalia uma única vez no teste.

Perceba que a busca pelo valor do threashold é efetuada sem olhar o conjunto de teste. Além disso, foi usado o F-beta e não só o recall porque o recall sozinho é maximizado com limiar 0 (tudo vira fraude). Com beta = 2, a regra "falso negativo custa mais que falso positivo" entra na escolha sem exigir valores de custo, e o beta é configurável (`BETA`).


| Model                           |   Recall (fraud) |   Precision (fraud) |   F1 (fraud) |
|:--------------------------------|-----------------:|--------------------:|-------------:|
| RF (GridSearch, thr=0.3)        |           0.8776 |              0.5513 |       0.6772 |
| RF (GridSearch, auto thr=0.374) |           0.8469 |              0.664  |       0.7444 |
| XGBoost                         |           0.8367 |              0.8817 |       0.8586 |
| Random Forest                   |           0.7449 |              0.9605 |       0.8391 |
| Logistic Regression             |           0.6531 |              0.8312 |       0.7314 |

![Escolha do limiar](figures/threshold_selection.png)

### O que o SHAP mostrou

O SHAP mostra o quanto cada variável empurrou uma transação para a categoria "fraude" ou para a categoria "normal". Ele é calculado para o XGBoost em uma amostra de 200 transações do teste, depois de aplicar o mesmo scaler com que o modelo foi treinado. A importância das variáveis do Random Forest também é apresentada.

> **TODO (depois de rodar o notebook):** resuma as principais variáveis do ranking SHAP impresso na seção 6b e dos gráficos abaixo, e diga se concordam com a importância do Random Forest.

![SHAP - barras](figures/shap_bar.png)

![SHAP - beeswarm](figures/shap_beeswarm.png)

![Importância das variáveis do Random Forest](figures/feature_importance.png)

## 5. O que mudei em relação ao que a Expert fez em aula

O roteiro da Expert é: log do valor, `StandardScaler`, separação com `stratify`, baseline de Regressão Logística, Random Forest com `class_weight="balanced"`, XGBoost, curvas ROC e de precisão e recall, depois `Pipeline` com limiar de 0,3 e `GridSearchCV` pelo recall, e por fim importância das variáveis e SHAP. Este projeto segue esse mesmo caminho, mas com as diferenças apontadas abaixo:

- **Pipeline desde o início:** o roteiro introduz o `Pipeline` na etapa de ajuste; aqui todo modelo já nasce dentro de um, então o scaler é sempre ajustado só no treino.
- **Limiar automático:** além de fixar 0,3 na mão, o limiar é escolhido maximizando o F-beta em probabilidades out-of-fold, com um gráfico mostrando a escolha. O limiar de 0,3 é mostrado como referência para termos de comparar os dois.
- **Relatório de classificação de todos os modelos**, não só do modelo ajustado.
- **SHAP no espaço certo:** o XGBoost é treinado com dados padronizados, então o SHAP também é calculado sobre dados padronizados (e plotado com os valores originais das variáveis). Calcular sobre dados sem padronizar não corresponderia ao que o modelo foi treinado e realmente enxerga.
- **Saídas extras:** ranking de SHAP médio e tabela de resultados em Markdown.
- **Ideia de evolução implementada:** levar o Random Forest para o `Pipeline` com ajuste de limiar.

## 6. Estrutura do projeto e como executar

```
.
├── fraud_detector.ipynb   # notebook principal (com as saídas salvas)
├── fraud_detector.py      # mesmo pipeline em formato de script (sem display)
├── README.md
└── figures/               # gráficos e tabelas gerados na execução
```

Requer Python 3.9 ou superior.

**Google Colab:** abra o `fraud_detector.ipynb` e execute todas as células (a primeira célula realiza a instalação dos módulos `xgboost`, `shap` e `tabulate`).

**Localmente:**

```bash
pip install pandas numpy scikit-learn xgboost shap matplotlib tabulate jupyter
jupyter notebook fraud_detector.ipynb
# ou, como script:
python fraud_detector.py
```

A execução completa leva alguns minutos, principalmente por causa do `GridSearchCV` e do cálculo do SHAP. O notebook e o script implementam o mesmo pipeline; se alterar um, replique a mudança no outro.

### Configuração

As constantes no início do notebook controlam a execução:

| Constante | Padrão | Função |
|---|---|---|
| `URL` | link da base | Origem dos dados |
| `TARGET` | `"Class"` | Coluna alvo |
| `RANDOM_STATE` | `42` | Seed da separação, dos modelos, da CV e da amostra do SHAP |
| `TEST_SIZE` | `0.2` | Fração do teste |
| `FIXED_THRESHOLD` | `0.3` | Limiar fixo de referência |
| `BETA` | `2` | Peso do recall na escolha automática do limiar |
| `N_FOLDS_THRESHOLD` | `5` | Folds da validação cruzada out-of-fold |
| `SHAP_SAMPLE_SIZE` | `200` | Tamanho da amostra para o SHAP |
| `FIG_DIR` | `figures/` | Pasta de saída |

### Arquivos gerados (`figures/`)

| Arquivo | Conteúdo |
|---|---|
| `model_comparison.csv` | Recall, precisão e F1 dos três modelos (limiar 0,5) |
| `final_results.csv` | Tabela consolidada, incluindo o Random Forest nos limiares fixo e automático |
| `roc_curve.png` | Curvas ROC |
| `precision_recall_curve.png` | Curvas de precisão e recall |
| `threshold_selection.png` | Escolha automática do limiar |
| `feature_importance.png` | Top 15 variáveis do Random Forest |
| `shap_bar.png`, `shap_beeswarm.png` | Explicação SHAP do XGBoost |

## 7. Limitações e próximos passos

- **Poucas fraudes:** com tão poucos exemplos positivos, a curva do F-beta mostrou-se ruidosa e também fica plana perto do máximo, então limiares vizinhos são praticamente equivalentes.
- **Recall do limiar automático:** o F2 equilibra recall e precisão, então o limiar escolhido pode dar recall menor que o 0,3 fixo. Se houver um recall mínimo exigido, podemos aumentar o valor de `BETA` ou adicionar essa restrição ao código.
- **Custos reais:** com custos de verdade (valor perdido por fraude não detectada vs. custo de revisar um alerta, possivelmente usando `Amount`), o F-beta pode ser trocado por custo esperado.
- **Ideias para evoluir:** comparar undersampling e oversampling pelo recall, ampliar a busca do `GridSearchCV`, criar variáveis de comportamento ao longo do tempo (transações em sequência) e/ou testar outros classificadores.
