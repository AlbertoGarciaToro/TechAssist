import sys
from pathlib import Path

import joblib

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))  # joblib necesita importar `preprocessing`

_modelo = joblib.load(RAIZ / "models" / "classifier.pkl")


def predecir(texto: str):
    """Devuelve (intención, confianza)."""
    probs = _modelo.predict_proba([texto])[0]
    i = probs.argmax()
    return _modelo.classes_[i], float(probs[i])
