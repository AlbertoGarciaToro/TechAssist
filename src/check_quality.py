import pandas as pd
from preprocessing import preprocesar

train = pd.read_csv("data/train.csv", encoding="utf-8")
test = pd.read_csv("data/test.csv", encoding="utf-8")

train["clave"] = train["text"].apply(preprocesar)
test["clave"] = test["text"].apply(preprocesar)

# 1. Casi-duplicados dentro del train (mismo texto tras normalizar)
casi = train[train.duplicated(subset="clave", keep=False)]
print("Casi-duplicados en train:", len(casi))
print(casi.sort_values("clave")[["text", "intent"]])

# 2. Casi-duplicados con distinta etiqueta (contradicciones ocultas)
conf = train.groupby("clave")["intent"].nunique()
print("\nClaves con más de una etiqueta:", (conf > 1).sum())

# 3. Solapamiento train/test (solo se cuenta, no se usa el test para decidir)
solapa = set(train["clave"]) & set(test["clave"])
print("\nFrases del test que ya están en el train:", len(solapa))