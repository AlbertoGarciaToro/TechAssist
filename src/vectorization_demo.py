import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from preprocessing import preprocesar

train = pd.read_csv("data/train.csv", encoding="utf-8")

vectorizador = TfidfVectorizer(
    preprocessor=preprocesar,
    token_pattern=r"\S+",
    ngram_range=(1, 2),
    sublinear_tf=True,
)

# fit_transform: aprende vocabulario + IDF y transforma el train
X = vectorizador.fit_transform(train["text"])

print("Forma de la matriz (frases x características):", X.shape)
densidad = X.nnz / (X.shape[0] * X.shape[1])
print(f"Porcentaje de celdas distintas de cero: {densidad:.2%}")

# Términos con mayor peso promedio por intención (solo exploración del train)
terminos = np.array(vectorizador.get_feature_names_out())
for intencion in sorted(train["intent"].unique()):
    filas = (train["intent"] == intencion).to_numpy()
    promedio = np.asarray(X[filas].mean(axis=0)).ravel()
    top = terminos[promedio.argsort()[::-1][:6]]
    print(f"{intencion:22} -> {', '.join(top)}")

# Una frase que NO está en el dataset: transform, nunca fit
nueva = "no logro conectarme a mi red inalambrica"
v = vectorizador.transform([nueva])
activos = v.nonzero()[1]
print("\nFrase nueva:", nueva)
print("Características activadas:", terminos[activos].tolist())