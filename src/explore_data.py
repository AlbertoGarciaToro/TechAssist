import pandas as pd

# 1. Cargar el dataset
train = pd.read_csv("data/train.csv", encoding="utf-8")

# 2. Estructura general
print("Filas y columnas:", train.shape)
print(train.columns.tolist())
print("\nNulos por columna:")
print(train.isnull().sum())

# 3. Balance de clases
print("\nEjemplos por intención:")
print(train["intent"].value_counts())

# 4. Duplicados exactos
duplicados = train[train.duplicated(subset="text", keep=False)]
print("\nTextos duplicados:", len(duplicados))
print(duplicados.sort_values("text"))

# 5. Un mismo texto con etiquetas distintas (contradicciones)
conflictos = train.groupby("text")["intent"].nunique()
print("\nTextos con más de una etiqueta:", (conflictos > 1).sum())

# 6. Longitud de las frases (en palabras)
train["n_palabras"] = train["text"].str.split().str.len()
print("\nPalabras por frase:")
print(train["n_palabras"].describe())