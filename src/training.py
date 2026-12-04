import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocessing import preprocesar

SEMILLA = 42  # misma semilla = resultados reproducibles

train = pd.read_csv("data/train.csv", encoding="utf-8")
X = train["text"]
y = train["intent"]


def crear_vectorizador():
    return TfidfVectorizer(
        preprocessor=preprocesar,
        token_pattern=r"\S+",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )


modelos = {
    "Naive Bayes": Pipeline([
        ("tfidf", crear_vectorizador()),
        ("clf", MultinomialNB(alpha=0.1)),
    ]),
    "Regresión logística": Pipeline([
        ("tfidf", crear_vectorizador()),
        ("clf", LogisticRegression(
            C=10, max_iter=1000, class_weight="balanced", random_state=SEMILLA
        )),
    ]),
}

# Mismas particiones para ambos modelos
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

metricas = {
    "accuracy": "accuracy",
    "precision": "precision_macro",
    "recall": "recall_macro",
    "f1": "f1_macro",
}

for nombre, pipeline in modelos.items():
    r = cross_validate(pipeline, X, y, cv=cv, scoring=metricas)
    print(f"\n{nombre}")
    for m in metricas:
        valores = r[f"test_{m}"]
        print(f"  {m:10} {valores.mean():.3f} (+/- {valores.std():.3f})")