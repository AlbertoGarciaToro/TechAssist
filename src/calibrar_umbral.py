import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from preprocessing import preprocesar

SEMILLA = 42
train = pd.read_csv("data/train.csv", encoding="utf-8")
X, y = train["text"], train["intent"]


pipe = Pipeline([
    ("tfidf", TfidfVectorizer(preprocessor=preprocesar, token_pattern=r"\S+", sublinear_tf=True)),
    ("clf", LogisticRegression(C=10, max_iter=1000, class_weight="balanced", random_state=SEMILLA)),
])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

# Probabilidades de cada frase, predichas sin haberla visto
probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")
clases = np.array(sorted(y.unique()))
pred = clases[probs.argmax(axis=1)]
conf = probs.max(axis=1)
acierto = pred == y.to_numpy()

print(f"Confianza media en aciertos: {conf[acierto].mean():.3f}")
print(f"Confianza media en errores:  {conf[~acierto].mean():.3f}\n")

print("umbral | % que responde | accuracy al responder | % rechazado")
for u in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
    responde = conf >= u
    acc = acierto[responde].mean()
    print(f"{u:6.2f} | {responde.mean():14.1%} | {acc:21.1%} | {1 - responde.mean():10.1%}")


