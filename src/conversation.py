import json
import random
import re

from prediction import RAIZ, predecir
from preprocessing import normalizar

UMBRAL = 0.25  # calibrado con validación cruzada sobre el train (calibrar_umbral.py)
MAX_PALABRAS_RESPUESTA = 6  # una respuesta de seguimiento es corta

# Fuertes: casi nunca significan otra cosa
SI_FUERTE = {"si", "sip", "simon", "claro", "funciono", "funciona", "resolvio",
             "resuelto", "listo", "exacto", "orale", "aja", "arre", "jalo",
             "sirvio", "quedo", "perfecto", "excelente", "gracias", "efectivamente"}
NO_FUERTE = {"no", "nop", "nel", "nanai", "nambre", "nones", "negativo",
             "sigue", "igual", "persiste", "tampoco", "todavia", "aun",
             "fallando", "falla", "fallo"}

# Débiles: solo cuentan si el mensaje tiene 2 palabras o menos
SI_DEBIL = {"ya", "va", "sale", "dale", "ok", "okey", "bien"}
NO_DEBIL = {"nada", "mismo", "peor"}

# Frases de varias palabras (se buscan dentro del texto normalizado)
SI_FRASES = ["ya quedo", "ya jalo", "ya sirvio", "ya funciona", "ya prendio",
             "ahi va", "todo bien", "problema resuelto", "ya esta"]
NO_FRASES = ["ni madres", "para nada", "que va", "sigue igual", "no jalo",
             "no sirvio", "no quedo", "sigue mal", "el mismo problema", "sin cambios"]

# Mensajes sin contenido técnico: se pide más información
AMBIGUAS = {"no funciona", "pero no funciona", "ayuda", "ayudame", "que hago",
            "de que hablas", "de que me hablas", "no sirve", "no se", "algo falla",
            "tengo un problema", "tengo un error"}
# Palabras sueltas que sí pueden ir directo al clasificador
UNA_PALABRA_OK = {"hola", "gracias", "adios", "chao", "hey", "buenas", "bye", "saludos"}


def _cargar(nombre):
    with open(RAIZ / "data" / nombre, encoding="utf-8") as f:
        return json.load(f)


class Chatbot:
    def __init__(self):
        self.flows = _cargar("flows.json")
        self.resp = _cargar("responses.json")
        self.reiniciar()

    def reiniciar(self):
        """Borra todo el contexto de la conversación."""
        self.estado = {"intencion": None, "paso": None, "rama": None,
                       "solucion": 0, "historial": []}

    def _elegir(self, clave):
        return random.choice(self.resp[clave])

    # ---------- turno principal ----------
    def responder(self, texto: str) -> str:
        e = self.estado
        texto_n = normalizar(texto)
        respuesta = None

        # 1) Si hay pregunta pendiente, interpretar como respuesta (contexto)
        if e["paso"] == "esperando_opcion":
            respuesta = self._interpretar_opcion(texto_n)

        elif e["paso"] == "esperando_resultado":
            tokens = set(texto_n.split())
            intencion, conf = predecir(texto)
            # Problema técnico nuevo, claro y no corto: es un tema nuevo, no un sí/no
            es_problema_nuevo = (intencion in self.flows and conf >= 0.5
                                 and intencion != e["intencion"] and len(tokens) > 3)
            if not es_problema_nuevo:
                respuesta = self._interpretar_resultado(tokens, texto_n)

        # 2) Si no encajó como respuesta, pasa al clasificador
        if respuesta is None:
            respuesta = self._clasificar(texto)

        e["historial"].append(("usuario", texto))
        e["historial"].append(("bot", respuesta))
        return respuesta

    # ---------- interpretación por contexto ----------
    def _interpretar_opcion(self, texto_n):
        flujo = self.flows[self.estado["intencion"]]
        for rama, palabras in flujo["opciones"].items():
            if any(re.search(rf"\b{p}\b", texto_n) for p in palabras):
                self.estado.update(rama=rama, solucion=0, paso="esperando_resultado")
                return self._dar_solucion()
        return None

    def _interpretar_resultado(self, tokens, texto_n):
        e = self.estado
        if len(tokens) > MAX_PALABRAS_RESPUESTA:
            return None

        corto = len(tokens) <= 2
        dice_no = (bool(tokens & NO_FUERTE)
                   or (corto and bool(tokens & NO_DEBIL))
                   or any(f in texto_n for f in NO_FRASES))
        dice_si = (bool(tokens & SI_FUERTE)
                   or (corto and bool(tokens & SI_DEBIL))
                   or any(f in texto_n for f in SI_FRASES))

        # Si trae ambos ("si pero sigue igual"), gana el NO: es el error menos costoso
        if dice_no:
            e["solucion"] += 1
            if e["solucion"] >= len(self.flows[e["intencion"]]["ramas"][e["rama"]]):
                respuesta = self._elegir("escalar")
                self.reiniciar()
                return respuesta
            return self._dar_solucion()
        if dice_si:
            respuesta = self._elegir("resuelto")
            self.reiniciar()
            return respuesta
        return None

    def _dar_solucion(self):
        e = self.estado
        variantes = self.flows[e["intencion"]]["ramas"][e["rama"]][e["solucion"]]
        return f"{random.choice(variantes)} {self._elegir('seguimiento')}"

    # ---------- clasificación ----------
    def _clasificar(self, texto):
        e = self.estado
        texto_n = normalizar(texto)
        n_palabras = len(texto_n.split())

        # Mensajes vagos: pedir detalles antes de gastar el clasificador
        vago = texto_n in AMBIGUAS or (n_palabras <= 1 and texto_n not in UNA_PALABRA_OK)
        if vago:
            return self._reformular(self._elegir("ambigua"))

        intencion, confianza = predecir(texto)

        # Baja confianza: pedir aclaración (sin perder el contexto)
        if confianza < UMBRAL:
            return self._reformular(self._elegir("fallback"))

        if intencion == "greeting":
            return self._elegir("greeting")
        if intencion == "goodbye":
            respuesta = self._elegir("goodbye")
            self.reiniciar()
            return respuesta
        if intencion == "out_of_domain":
            return self._elegir("out_of_domain")
        if intencion not in self.flows:
            return self._elegir("sin_flujo")

        # Misma intención con pregunta pendiente: repetir la pregunta
        if e["paso"] == "esperando_opcion" and intencion == e["intencion"]:
            return self._reformular(random.choice(self.flows[intencion]["preguntas"]))

        # Nuevo problema: iniciar su flujo
        e.update(intencion=intencion, paso="esperando_opcion", rama=None, solucion=0)
        return random.choice(self.flows[intencion]["preguntas"])

    def _reformular(self, texto):
        if self.estado["paso"] == "esperando_opcion":
            pregunta = random.choice(self.flows[self.estado["intencion"]]["preguntas"])
            return f"{self._elegir('no_entendido_opcion')} {pregunta}"
        return texto