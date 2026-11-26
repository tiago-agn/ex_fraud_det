# # Exercício de Detecção de Fraude em transações de Cartão de Crédito
#
# Este pipeline mostra um exercício de detecção fraude em transações de
# cartão de crédito: da carga dos dados à explicação do modelo,
# comparando algoritmos pelas métricas que importam quando a classe de
# interesse é rara.
#
# **Base de dados:**
# [`creditcard.csv`]
# (https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv),
# lida diretamente da URL.
#
# - `Time`: momento da transação
# - `Amount`: valor da transação
# - `V1`-`V28`: variáveis transformadas por PCA para proteger a
#   privacidade
# - `Class`: classificação real (1 = fraude, 0 = normal)
#
# **Etapas**
#
# 1. Exploração
# 2. Preparação (`log1p` em `Amount` + separação estratificada)
# 3. Treino e comparação: Regressão Logística, Random Forest e XGBoost
# 4. Curvas ROC e de precisão e recall
# 5. `GridSearchCV` (scoring = recall), limiar fixo de 0,3 e escolha
#   automática do limiar
# 6. Importância das variáveis + SHAP
# 7. Tabela final consolidada
#
# **Métrica principal:** recall da classe de fraude. Em detecção de
# fraude, deixar passar uma fraude (falso negativo) custa mais que um
# alarme falso (falso positivo).
#
# **Dependências:** `pip install pandas numpy scikit-learn xgboost shap
# matplotlib tabulate jupyter`


# ## 0. Setup
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from tqdm import tqdm


# --- Configuração ---
# Como pede a etapa Explore, a base é lida direto pelo link, sem baixar
# o arquivo. O CSV passa do limite de 100 MB do GitHub, então ele não
# vai para o repositório.
URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
TARGET = "Class"
# mesma seed em todo o projeto, para o resultado ser reproduzível
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Na etapa Ajuste, o limiar de decisão cai de 0,5 para 0,3 para pegar
# mais candidatos àfraudes.
FIXED_THRESHOLD = 0.3

# Extensão ao enunciado, o limiar também pode ser escolhido
# automaticamente: BETA dá ao recall mais peso que à precisão, e a
# validação cruzada usa N folds.
BETA = 2
N_FOLDS_THRESHOLD = 5

# Na etapa Explique, o SHAP roda sobre uma amostra do teste para não
# pesar a execução.
SHAP_SAMPLE_SIZE = 200

FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


# --- Funções auxiliares ---
def build_pipeline(estimator) -> Pipeline:
    """Encapsula o estimador em um Pipeline com StandardScaler."""
    # Prepare/Ajuste: padronização e modelo no mesmo Pipeline, assim o
    # scaler é ajustado só no treino e não vaza informação do teste.
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    """Recall, precisão e F1 da classe de fraude (arredondados em 4
    casas)."""
    # Avalie: métricas da classe de fraude, já que a acurácia engana
    # nesta base.
    return {
        "Recall (fraud)": round(recall_score(y_true, y_pred), 4),
        "Precision (fraud)": round(precision_score(y_true, y_pred), 4),
        "F1 (fraud)": round(f1_score(y_true, y_pred), 4),
    }


def save_figure(file_name: str, **kwargs) -> None:
    """Salva a figura atual em FIG_DIR, exibe no notebook e a fecha."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / file_name, dpi=150, **kwargs)
    plt.show()
    plt.close()


# ## 1. Exploração
#
# A prevalência das classes é extremamente desbalanceada: cerca de 99,8%
# das transações são normais e só 0,17% são fraude. Um modelo que
# respondesse "não é fraude" para tudo acertaria quase sempre e, mesmo
# assim, não serviria para nada, por isso a acurácia não ajuda aqui. O
# foco passa para a classe de fraude:
#
# - **Recall:** quantas das fraudes reais o modelo encontrou;
# - **Precisão:** quantas das transações marcadas como fraude eram mesmo
#   fraude;
# - **F1:** a média harmônica das duas.

# Exploração: carrega a base com o pandas direto do link e confere o
# formato e as primeiras linhas.
df = pd.read_csv(URL)
print("Shape:", df.shape)
df.head()


# Exploração: medir a proporção de fraudes com
# value_counts(normalize=True) e conferir também a contagem absoluta de
# cada classe.
print("Class proportions (value_counts normalize):")
print(df[TARGET].value_counts(normalize=True).round(5))

print("\nAbsolute counts:")
print(df[TARGET].value_counts())


# ## 2. Preparação
#
# * `Amount` é passada por `np.log1p` ($log(1+x)$) para suavizar a
#   assimetria da distribuição (a coluna original é removida).
# * A divisão treino/teste (80/20) é **estratificada**, preservando a
#   proporção de fraudes em ambos os conjuntos.
# * O `StandardScaler` fica dentro do `Pipeline` de cada modelo (seção
#   3), garantindo ajuste apenas nos dados de treino.

# Preparação: Log do valor com np.log1p; a coluna Amount original é
# descartada.
df["Amount_log"] = np.log1p(df["Amount"])

X = df.drop(columns=[TARGET, "Amount"])
y = df[TARGET]

# Separa treino e teste com stratify, mantendo a proporção de fraudes
# nos dois.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

print("Train:", X_train.shape, "| Test:", X_test.shape)
print("Frauds in train:", int(y_train.sum()), "| in test:", int(y_test.sum()))


# ## 3. Treinamento e comparação de modelos
#
# Cada modelo lida com o desbalanceamento de uma forma distinta:
#
# * **Logistic Regression:** sem ajuste para desbalanceamento
#   (baseline).
# * **Random Forest:** `class_weight="balanced"`, aumentando o peso da
#   classe de fraude.
# * **XGBoost:** `scale_pos_weight` = negativos / positivos.

scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

# Treinamento: Regressão logística como baseline, comparada com Random
# Forest (class_weight='balanced', mais peso para a fraude) e com
# XGBoost.
models = {
    "Logistic Regression": build_pipeline(
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    ),
    "Random Forest": build_pipeline(
        RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    ),
    "XGBoost": build_pipeline(
        XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
        )
    ),
}


results = []
probas = {}

# Treinamento e avaliação dos modelos
for name, pipe in models.items():
    print(f"Training: {name} ...")
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    probas[name] = pipe.predict_proba(X_test)[:, 1]
    results.append({"Model": name, **compute_metrics(y_test, y_pred)})

    # Relatório de classificação de cada modelo (limiar padrão 0,5).
    print(f"\n=== Classification report: {name} (threshold=0.5) ===")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Fraud"], digits=4))

results_df = (
    pd.DataFrame(results)
    .sort_values("Recall (fraud)", ascending=False)
    .reset_index(drop=True)
)
results_df.to_csv(FIG_DIR / "model_comparison.csv", index=False)

print("=== Model comparison (threshold=0.5) ===")
results_df


# ## 4. Curvas ROC e Precision-Recall
#
# Em problemas com classes desbalanceadas, a **curva Precision-Recall
# (PR)** é muito mais apropriada do que a **curva ROC**. Isso acontece
# porque a curva ROC usa a taxa de falsos positivos ($\text{FPR} =
# \frac{\text{FP}}{\text{FP} + \text{TN}}$), cujo denominador inclui
# todas as transações legítimas. Como o volume de transações normais é
# muito maior do que o volume de transações fraudulentas, centenas de
# alarmes falsos podem mal alterar o $\text{FPR}$, fazendo o modelo
# parecer (errôneamente) quase perfeito. Já a **curva PR** compara os
# alarmes falsos diretamente com as fraudes reais detectadas
# ($\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$),
# expondo imediatamente quando o modelo está gerando falso positivo
# demais.

def plot_roc_curves(probas: dict, y_true) -> None:
    """Plota e salva as curvas ROC e os valores de AUC para cada modelo."""
    plt.figure(figsize=(7, 6))
    for name, proba in probas.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC curve")
    plt.legend()
    save_figure("roc_curve.png")


def plot_precision_recall_curves(probas: dict, y_true) -> None:
    """Plota e salva as curvas Precision-Recall, mais informativas para
    classes desbalanceadas."""
    plt.figure(figsize=(7, 6))
    for name, proba in probas.items():
        precision, recall, _ = precision_recall_curve(y_true, proba)
        plt.plot(recall, precision, label=name)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall curve")
    plt.legend()
    save_figure("precision_recall_curve.png")


# Gera e salva os dois gráficos comparativos no conjunto de teste.
plot_roc_curves(probas, y_test)
plot_precision_recall_curves(probas, y_test)


# ## 5. GridSearchCV (scoring = recall) e limiar de decisão
#
# O Random Forest é ajustado via `GridSearchCV` com seleção por
# **recall** (validação cruzada em 3 dobras). Em seguida, o corte na
# probabilidade prevista é reduzido abaixo do padrão 0,5 para capturar
# mais fraudes: primeiro com um limiar fixo de 0,3 e depois com um
# escolhido automaticamente (seção 5b).

# Monta o pipeline com pré-processamento e Random Forest balanceado para
# busca em grade.
pipeline_rf = build_pipeline(
    RandomForestClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
)

param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [None, 10],
    "model__min_samples_leaf": [1, 5],
}

# Otimiza os hiperparâmetros priorizando recall em validação cruzada de
# 3 folds.
grid = GridSearchCV(
    pipeline_rf,
    param_grid,
    scoring="recall",
    cv=3,
    n_jobs=-1,
    verbose=1,
)
grid.fit(X_train, y_train)

print("Best parameters:", grid.best_params_)
print("Best recall (CV):", round(grid.best_score_, 4))


y_proba_grid = grid.predict_proba(X_test)[:, 1]

# Reduz o limiar em relação ao 0,5 padrão para aumentar a sensibilidade
# a fraudes. Ver valor de FIXED_THRESHOLD na etapa de configuração
y_pred_fixed = (y_proba_grid >= FIXED_THRESHOLD).astype(int)

print(f"=== Classification report with threshold {FIXED_THRESHOLD} ===")
print(
    classification_report(
        y_test, y_pred_fixed, target_names=["Normal", "Fraud"], digits=4
    )
)


# ### 5b. Seleção automática de limiar
#
# O corte em 0,3 foi definido na mão e corresponde ao valor utilizado na
# video aula. Aqui, nós vamos determinar o valor seguindo um critério
# reprodutível.
#
# **Algoritmo**
#
# 1. Gerar probabilidades out-of-fold (OOF) no conjunto de treino.
# 2. Avaliar **todos** os limiares candidatos (cada probabilidade
#   distinta observada), extraídos de `precision_recall_curve`.
# 3. Calcular o escore **F-beta** com beta = 2 para cada candidato.
# 4. Escolher o limiar que maximiza o F-beta (em caso de empate, o maior
#   valor, que gera menos alertas).
# 5. Congelar o limiar e avaliá-lo **uma única vez** no conjunto de
#   teste.
#
# Cabe salientar que a geração das probabilidades *out-of-fold* (OOF)
# ocorre no conjunto de treino, usando validação cruzada estratificada a
# partir da configuração do melhor estimador do grid. A cada partição
# (subconjunto de validação), um modelo é treinado apenas nas demais
# partições e pontua a partição de validação, garantindo que nenhuma
# transação receba pontuação de um modelo que a utilizou durante o
# treinamento.
#
# **Por que esse desenho**
#
# Olhar apenas para o *recall* levaria a um limiar igual a zero,
# marcando tudo como fraude e gerando alarmes falsos em excesso. O
# **F-beta** evita isso ao penalizar falsos positivos, e o valor $\beta
# = 2$ dá mais peso à captura de fraudes do que à precisão, traduzindo a
# prioridade do negócio sem exigir custos financeiros exatos (e mantendo
# o parâmetro ajustável via `BETA`). Para evitar vazamento de dados e
# uma avaliação otimista demais, o limiar é escolhido usando
# probabilidades *out-of-fold* no treino, deixando o conjunto de teste
# intacto para a prova final. A busca é feita diretamente sobre todos os
# pontos da curva Precision-Recall. Vale lembrar que, com poucas
# fraudes, a curva de F-beta apresenta ruído próximo ao pico; se houver
# custos financeiros reais disponíveis, basta substituir o F-beta pelo
# custo esperado sem alterar a estrutura do código.

# Seleção automática do limiar ótimo maximizando F-beta em
# probabilidades out-of-fold, mantendo o conjunto de teste isolado.
def threshold_curve(y_true, y_proba, beta: float = BETA) -> pd.DataFrame:
    """Calcula precision, recall e F-beta para todos os limiares
    candidatos da curva PR."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # Descarta o último ponto (precision=1, recall=0), pois não possui
    # threshold associado.
    precision, recall = precision[:-1], recall[:-1]

    # Calcula o escore F-beta evitando divisão por zero quando precision
    # e recall são nulos.
    denominator = beta**2 * precision + recall
    f_beta = np.divide(
        (1 + beta**2) * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return pd.DataFrame(
        {"threshold": thresholds, "precision": precision, "recall": recall, "f_beta": f_beta}
    )

def select_threshold(curve: pd.DataFrame) -> float:
    """Retorna o limiar que maximiza F-beta."""
    best = curve["f_beta"].max()
    # Em empates no máximo de F-beta escolhemos o maior limiar para
    # exigir maior probabilidade e reduzir alertas sem perder F-beta.
    return float(curve.loc[curve["f_beta"] == best, "threshold"].max())

def plot_threshold_selection(curve: pd.DataFrame, best_threshold: float, references=(0.3, 0.5)) -> None:
    """Plota o comportamento das métricas por limiar e destaca o ponto
    de operação na curva PR."""
    best = curve.loc[curve["threshold"] == best_threshold].iloc[0]
    f_label = f"F{BETA:g}"

    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Painel esquerdo: evolução de recall, precision e F-beta ao longo
    # dos limiares.
    ax1.plot(curve["threshold"], curve["recall"], label="Recall")
    ax1.plot(curve["threshold"], curve["precision"], label="Precision")
    ax1.plot(curve["threshold"], curve["f_beta"], label=f_label, linewidth=2.5)
    for i, ref in enumerate(references):
        ax1.axvline(ref, color="gray", linestyle=":", label="Reference thresholds" if i == 0 else None)
    ax1.axvline(
        best_threshold, color="red", linestyle="--",
        label=f"Selected = {best_threshold:.3f} ({f_label} = {best['f_beta']:.3f})",
    )
    ax1.set_xlabel("Threshold")
    ax1.set_ylabel("Metric value")
    ax1.set_title(f"Metrics by threshold (OOF, train) - criterion: max {f_label}")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)

    # Painel direito: curva Precision-Recall OOF com destaque para o
    # ponto escolhido.
    ax2.plot(curve["recall"], curve["precision"])
    ax2.scatter(
        best["recall"], best["precision"], color="red", s=90, zorder=3,
        label=f"Selected point (recall={best['recall']:.3f}, precision={best['precision']:.3f})",
    )
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall curve (OOF, train)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15))

    save_figure("threshold_selection.png", bbox_inches="tight")


# 1) Probabilidades out-of-fold no treino (o teste não é tocado)
cv_threshold = StratifiedKFold(
    n_splits=N_FOLDS_THRESHOLD, shuffle=True, random_state=RANDOM_STATE
)
oof_proba = cross_val_predict(
    clone(grid.best_estimator_),
    X_train,
    y_train,
    cv=cv_threshold,
    method="predict_proba",
)[:, 1]

# 2-4) Varredura exaustiva e escolha pelo máximo F-beta
curve = threshold_curve(y_train, oof_proba)
best_threshold = select_threshold(curve)

print(f"Selected threshold (max F{BETA:g} on OOF): {best_threshold:.4f}")
print(curve.loc[curve["threshold"] == best_threshold].round(4).to_string(index=False))

plot_threshold_selection(curve, best_threshold)


# 5) Avaliação única no teste com o threshold congelado
y_pred_auto = (y_proba_grid >= best_threshold).astype(int)

print(f"=== Classification report with automatic threshold ({best_threshold:.3f}) ===")
print(
    classification_report(
        y_test, y_pred_auto, target_names=["Normal", "Fraud"], digits=4
    )
)


# ## 6. Importância de variáveis e SHAP

# ### 6a. Importância de variáveis (Random Forest do grid)

# Explicação da importância das variáveis do Random Forest escolhido
# pelo grid.
rf_final = grid.best_estimator_.named_steps["model"]
importances = pd.Series(
    rf_final.feature_importances_, index=X_train.columns
).sort_values(ascending=False)

print("Top 15 features (Random Forest):")
print(importances.head(15).round(4).to_string())

plt.figure(figsize=(9, 6))
importances.head(15).sort_values().plot.barh()
plt.title("Top 15 most important features (Random Forest)")
plt.xlabel("Importance")
save_figure("feature_importance.png")


# ### 6b. SHAP (XGBoost)
#
# O SHAP mostra o quanto cada variável empurrou uma dada transação em
# direção a "fraude" ou "normal". Como o modelo XGBoost é treinado em
# dados *padronizados*, a amostra passa pelo mesmo `StandardScaler`
# ajustado antes de os valores de SHAP serem calculados; os gráficos
# exibem, em seguida, os valores originais das variáveis.

def save_shap_summary(shap_values, shap_sample: pd.DataFrame, file_name: str, **kwargs) -> None:
    """Gera e salva um gráfico resumo de SHAP usando os valores
    originais da amostra."""
    plt.figure()
    shap.summary_plot(shap_values, shap_sample, show=False, **kwargs)
    save_figure(file_name, bbox_inches="tight")


# Explica as decisões do modelo XGBoost no conjunto de teste com valores
# de SHAP.
xgb_pipeline = models["XGBoost"]
xgb_scaler = xgb_pipeline.named_steps["scaler"]
xgb_model = xgb_pipeline.named_steps["model"]
explainer = shap.TreeExplainer(xgb_model)

# Seleciona uma subamostra reprodutível do teste para manter o cálculo
# de SHAP viável.
shap_sample = X_test.sample(n=SHAP_SAMPLE_SIZE, random_state=RANDOM_STATE)

# Aplica o mesmo scaler ajustado no treino para calcular o SHAP no
# espaço padronizado que o XGBoost enxergou, preservando índices e nomes
# das colunas.
shap_sample_scaled = pd.DataFrame(
    xgb_scaler.transform(shap_sample),
    columns=shap_sample.columns,
    index=shap_sample.index,
)
shap_values = explainer.shap_values(shap_sample_scaled)

# Passa `shap_sample` (escala original) para que os gráficos exibam
# magnitudes reais das variáveis, mantendo correspondência exata linha a
# linha com `shap_values`.
save_shap_summary(shap_values, shap_sample, "shap_bar.png", plot_type="bar")
save_shap_summary(shap_values, shap_sample, "shap_beeswarm.png")

# Resume a importância global das variáveis pela média de |SHAP| na
# subamostra.
mean_abs_shap = pd.Series(
    np.abs(shap_values).mean(axis=0), index=shap_sample.columns
).sort_values(ascending=False)
print("Top 10 features by mean |SHAP| (XGBoost):")
print(mean_abs_shap.head(10).round(4).to_string())


# ## 7. Tabela consolidada final

# Consolida a comparação no conjunto de teste entre os modelos base e o
# Random Forest otimizado via GridSearchCV (avaliado tanto com o limiar
# fixo quanto com o automático).
grid_rows = [
    {
        "Model": f"RF (GridSearch, thr={FIXED_THRESHOLD})",
        **compute_metrics(y_test, y_pred_fixed),
    },
    {
        "Model": f"RF (GridSearch, auto thr={best_threshold:.3f})",
        **compute_metrics(y_test, y_pred_auto),
    },
]

# Reúne os resultados, ordena pelo recall da classe de fraude e exporta
# para CSV.
final_df = (
    pd.concat([results_df, pd.DataFrame(grid_rows)], ignore_index=True)
    .sort_values("Recall (fraud)", ascending=False)
    .reset_index(drop=True)
)
final_df.to_csv(FIG_DIR / "final_results.csv", index=False)

final_df


# Versão em Markdown da tabela, pronta para colar no README.md.
print(final_df.to_markdown(index=False))


# ### Sumário

print(f"""
- Dataset: {len(df):,} transactions | {int(df[TARGET].sum())} frauds ({df[TARGET].mean() * 100:.2f}%)
- Main metric: RECALL of the fraud class
- Tuning: GridSearchCV (scoring=recall)
- Fixed threshold: {FIXED_THRESHOLD} | automatic: {best_threshold:.3f} (max F{BETA:g} on OOF)
- Decision: prioritize recall, since in fraud detection a false negative costs more than a false positive
- Explainability: top features (Random Forest) and SHAP (XGBoost)
""")

print("Generated files:")
for path in sorted(FIG_DIR.iterdir()):
    print(f"  {path}")
