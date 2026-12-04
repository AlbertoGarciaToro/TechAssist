import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from conversation import Chatbot

st.set_page_config(page_title="TechAssist", page_icon="🛠️")
st.title("🛠️ TechAssist")
st.caption("Asistente de soporte técnico para tu computadora")

# El estado sobrevive entre interacciones: bot y mensajes se guardan en session_state
if "bot" not in st.session_state:
    st.session_state.bot = Chatbot()
    st.session_state.mensajes = [
        ("assistant", "¡Hola! Soy TechAssist. Cuéntame qué problema tienes con tu computadora.")
    ]

# Botón de reinicio (requisito: eliminar el contexto)
if st.sidebar.button("🔄 Nueva conversación"):
    st.session_state.bot.reiniciar()
    st.session_state.mensajes = [("assistant", "Conversación reiniciada. ¿En qué te ayudo?")]
    st.rerun()

# Muestra el historial
for rol, texto in st.session_state.mensajes:
    with st.chat_message(rol):
        st.write(texto)

# Entrada del usuario
if entrada := st.chat_input("Escribe tu mensaje..."):
    respuesta = st.session_state.bot.responder(entrada)
    st.session_state.mensajes.append(("user", entrada))
    st.session_state.mensajes.append(("assistant", respuesta))
    st.rerun()