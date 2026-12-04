import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer  # texto -> numerico 
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocessing import preprocesar

SEMILLA = 42  
train = pd.read_csv("data/train.csv", encoding="utf-8")
X, y = train["text"], train["intent"]     # unpacking
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)    # dividir datos conservando proposcion de clases


def pipeline(clf):
    tfidf = TfidfVectorizer(preprocessor=preprocesar, token_pattern=r"\S+", sublinear_tf=True) # texto -> numerico 
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


busquedas = {
    "Naive Bayes": (
        pipeline(MultinomialNB()),
        {"tfidf__ngram_range": [(1, 1), (1, 2)],
         "clf__alpha": [0.01, 0.05, 0.1, 0.3, 0.5, 1.0]},
    ),
    "Regresión logística": (
        pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEMILLA)),
        {"tfidf__ngram_range": [(1, 1), (1, 2)],
         "clf__C": [1, 10, 50, 100]},
    ),
}


for nombre, (pipe, grid) in busquedas.items():
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    gs.fit(X, y)
    print(f"\n=== {nombre} ===")
    print("Mejores parámetros:", gs.best_params_)
    print(f"F1 macro (CV): {gs.best_score_:.3f}")

    # Predicciones fuera de muestra (cada frase se predice sin haberla visto)
    pred = cross_val_predict(gs.best_estimator_, X, y, cv=cv)
    print(classification_report(y, pred, digits=3))

    # Confusiones más frecuentes (real -> predicho)
    conf = pd.crosstab(y, pred).stack()
    conf = conf.reset_index()
    conf.columns = ["real", "predicho", "n"]
    conf = conf[conf["real"] != conf["predicho"]].sort_values("n", ascending=False)
    print("Top confusiones:")
    print(conf.head(8).to_string(index=False))



errores = pd.DataFrame({
    "texto": X,
    "real": y,
    "predicho": pred
})

errores = errores[errores["real"] != errores["predicho"]]

print(errores.to_string(index=False))

