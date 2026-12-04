from conversation import Chatbot

bot = Chatbot()
print("TechAssist | 'nuevo' reinicia la conversación, 'salir' termina\n")
while True:
    mensaje = input("Tú: ").strip()
    if mensaje.lower() == "salir":
        break
    if mensaje.lower() == "nuevo":
        bot.reiniciar()
        print("Bot: Conversación reiniciada.\n")
        continue
    print(f"Bot: {bot.responder(mensaje)}\n")