import pandas as pd

from conversation import Chatbot
from prediction import RAIZ, predecir
from preprocessing import normalizar

resultados = []


def registrar(grupo, caso, ok, detalle=""):
    resultados.append({"grupo": grupo, "caso": caso,
                       "resultado": "PASS" if ok else "FAIL", "detalle": detalle})


# ---------- 1. Variantes y mensajes que no están en el train ----------
VARIANTES = {
    "wifi_connection": ["mi laptop ya no encuentra mi red", "no logro entrar al wifi de la oficina"],
    "internet_failure": ["tengo wifi pero no abre ninguna pagina", "el modem tiene luz roja y no navego"],
    "slow_computer": ["mi laptop va lentisima", "se pone pesada la computadora al abrir varios programas"],
    "software_installation": ["el instalador marca error al terminar", "quiero desinstalar una aplicacion y no me deja"],
    "software_error": ["mi aplicacion se cierra sola al abrirla", "excel dice que dejo de funcionar"],
    "boot_or_os_failure": ["mi pc no pasa del logo de windows", "me salio la pantalla azul otra vez"],
    "hardware_problem": ["mi teclado dejo de funcionar", "la pantalla de mi laptop parpadea"],
    "storage_problem": ["me quede sin espacio en el disco", "perdi unos archivos importantes"],
    "password_access": ["olvide mi contrasena de windows", "mi cuenta esta bloqueada"],
    "system_restore": ["quiero formatear mi laptop", "quiero dejar mi pc de fabrica"],
    "greeting": ["buenas que tal", "hola buen dia"],
    "goodbye": ["gracias por todo", "ya me voy hasta luego"],
    "out_of_domain": ["como cocino arroz rojo", "dime algo sobre la historia de roma"],
}

vistas = set(pd.read_csv(RAIZ / "data" / "train.csv", encoding="utf-8")["text"].map(normalizar))
for esperada, frases in VARIANTES.items():
    for f in frases:
        if normalizar(f) in vistas:
            print("OMITIDA (ya está en el train):", f)
            continue
        pred, conf = predecir(f)
        registrar("1. Variantes no vistas", f, pred == esperada,
                  f"esperada={esperada} | predicha={pred} ({conf:.2f})")

# ---------- 2. Conversaciones de varios turnos (se valida el estado) ----------
FLUJOS = [
    ("slow_computer", [
        ("mi pc esta muy lenta", {"intencion": "slow_computer", "paso": "esperando_opcion"}),
        ("todo el tiempo", {"rama": "siempre", "paso": "esperando_resultado", "solucion": 0}),
        ("no sigue igual", {"solucion": 1, "paso": "esperando_resultado"}),
    ]),
    ("wifi_connection", [
        ("no puedo conectarme al wifi", {"intencion": "wifi_connection", "paso": "esperando_opcion"}),
        ("no aparece mi red", {"rama": "no_ve_red", "paso": "esperando_resultado"}),
        ("ya funciono", {"intencion": None, "paso": None}),
    ]),
    ("storage_problem", [
        ("mi disco esta lleno", {"intencion": "storage_problem", "paso": "esperando_opcion"}),
        ("el externo", {"rama": "externo", "paso": "esperando_resultado"}),
        ("gracias", {"intencion": None, "paso": None}),
    ]),
    ("password_access", [
        ("no puedo acceder a mi cuenta", {"intencion": "password_access", "paso": "esperando_opcion"}),
        ("es mi correo de gmail", {"rama": "en_linea", "paso": "esperando_resultado"}),
        ("no sigue igual", {"solucion": 1, "paso": "esperando_resultado"}),
    ]),
    ("cambio de tema (saludo a mitad de flujo)", [
        ("no tengo internet", {"intencion": "internet_failure", "paso": "esperando_opcion"}),
        ("hola", {"intencion": "internet_failure", "paso": "esperando_opcion"}),
        ("no", {"rama": "otros_no", "paso": "esperando_resultado"}),
    ]),
]
for nombre, pasos in FLUJOS:
    bot = Chatbot()
    for i, (msg, esperado) in enumerate(pasos, 1):
        bot.responder(msg)
        fallos = {k: f"esperado={v}, real={bot.estado[k]}"
                  for k, v in esperado.items() if bot.estado[k] != v}
        registrar("2. Conversaciones multi-turno", f"{nombre} | turno {i}: {msg}",
                  not fallos, str(fallos) if fallos else "")

# ---------- 3. Preguntas ambiguas ----------
for msg in ["ayuda", "no funciona", "que hago", "tengo un problema"]:
    bot = Chatbot()
    r = bot.responder(msg)
    registrar("3. Ambiguas", msg, r in bot.resp["ambigua"])

# ---------- 4. Fuera de dominio (vale rechazar, fallback o pedir detalles) ----------
for msg in ["cual es la capital de francia", "recomiendame una pelicula para hoy",
            "como se hace un pastel de vainilla"]:
    bot = Chatbot()
    r = bot.responder(msg)
    ok = any(r in bot.resp[k] for k in ("out_of_domain", "fallback", "ambigua"))
    registrar("4. Fuera de dominio", msg, ok, r if not ok else "")

# ---------- 5. Reinicio de contexto ----------
bot = Chatbot()
bot.responder("mi pc esta muy lenta")
bot.responder("todo el tiempo")
bot.reiniciar()
e = bot.estado

registrar("5. Reinicio", "estado limpio tras reiniciar",
          e["intencion"] is None and e["paso"] is None and not e["historial"])
bot.responder("no")
registrar("5. Reinicio", "'no' tras reiniciar no continúa el flujo anterior",
          bot.estado["paso"] != "esperando_resultado")

# ---------- Resumen ----------
df = pd.DataFrame(resultados)
print(df.to_string(index=False))
print("\nResumen por grupo:")
print(df.groupby("grupo")["resultado"].apply(lambda s: f"{(s == 'PASS').sum()}/{len(s)}").to_string())
(RAIZ / "docs").mkdir(exist_ok=True)
df.to_csv(RAIZ / "docs" / "resultados_conversacionales.csv", index=False, encoding="utf-8")