import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score,
                             precision_score, recall_score)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocessing import preprocesar

SEMILLA = 42
train = pd.read_csv("data/train.csv", encoding="utf-8")
test = pd.read_csv("data/test.csv", encoding="utf-8")


def pipeline(clf):
    tfidf = TfidfVectorizer(preprocessor=preprocesar, token_pattern=r"\S+", sublinear_tf=True)
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


modelos = {
    "Naive Bayes": pipeline(MultinomialNB(alpha=0.5)),
    "Regresión logística": pipeline(
        LogisticRegression(C=10, max_iter=1000, class_weight="balanced", random_state=SEMILLA)
    ),
}

resultados = []
for nombre, modelo in modelos.items():
    modelo.fit(train["text"], train["intent"])
    pred = modelo.predict(test["text"])

    resultados.append({
        "modelo": nombre,
        "accuracy": accuracy_score(test["intent"], pred),
        "precision_macro": precision_score(test["intent"], pred, average="macro", zero_division=0),
        "recall_macro": recall_score(test["intent"], pred, average="macro", zero_division=0),
        "f1_macro": f1_score(test["intent"], pred, average="macro", zero_division=0),
    })

    print(f"\n=== {nombre} (TEST) ===")
    print(classification_report(test["intent"], pred, digits=3, zero_division=0))

    # Matriz de confusión
    fig, ax = plt.subplots(figsize=(10, 9))
    ConfusionMatrixDisplay.from_predictions(
        test["intent"], pred, xticks_rotation=60, ax=ax, colorbar=False
    )
    ax.set_title(f"Matriz de confusión - {nombre}")
    plt.tight_layout()
    plt.savefig(f"docs/matriz_{nombre.replace(' ', '_')}.png", dpi=150)
    plt.close()

    # Errores del test (para el análisis del reporte)
    errores = test.assign(predicho=pred)
    errores = errores[errores["intent"] != errores["predicho"]]
    print(f"Errores: {len(errores)} de {len(test)}")
    print(errores.to_string(index=False))

print("\n=== Comparación final ===")
print(pd.DataFrame(resultados).round(3).to_string(index=False))

# Guardado del modelo seleccionado (por validación cruzada, no por el test)
joblib.dump(modelos["Regresión logística"], "models/classifier.pkl")
print("\nModelo guardado en models/classifier.pkl")