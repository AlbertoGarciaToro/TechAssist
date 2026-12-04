import re
import unicodedata
from nltk.stem.snowball import SnowballStemmer

_stemmer = SnowballStemmer("spanish")

# Stopwords mínimas: solo artículos y preposiciones. NO incluye "no" ni "qué/cómo".
STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas",
    "de", "del", "al", "a", "en", "y", "o", "por", "para",
    "con", "se", "lo", "me", "mi", "mis", "es",
}


def normalizar(texto: str) -> str:
    """Minúsculas, sin acentos, sin signos, con 'wi-fi' unificado a 'wifi'."""
    texto = texto.lower()
    # Descompone letras acentuadas (á -> a + acento) y descarta el acento
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    # Unifica variantes de wifi
    texto = re.sub(r"wi[\s\-]?fi", "wifi", texto)
    # Deja solo letras, números y espacios
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    # Colapsa espacios múltiples
    return re.sub(r"\s+", " ", texto).strip()


def tokenizar(texto: str) -> list[str]:
    """Parte el texto normalizado en palabras."""
    return texto.split()


def preprocesar(texto: str) -> str:
    """Pipeline completo: normaliza, tokeniza, quita stopwords y aplica stemming."""
    tokens = tokenizar(normalizar(texto))
    filtrados = [t for t in tokens if t not in STOPWORDS]
    # Si la frase quedó vacía (ej. "a"), conserva los tokens originales
    if not filtrados:
        filtrados = tokens  
    return " ".join(_stemmer.stem(t) for t in filtrados)


if __name__ == "__main__":
    ejemplos = [
        "¿No me CONECTA al Wi-Fi?",
        "Mi contraseña no funciona",
        "mi contrasena no funciona",
        "Qué tal",
        "Me sale pantalla azul",
    ]
    for e in ejemplos:
        print(f"{e!r:35} -> {preprocesar(e)!r}")