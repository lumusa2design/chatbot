import os
from dotenv import load_dotenv
import streamlit as st
from openai import OpenAI

# ----------------------------
# Configuración inicial
# ----------------------------
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("No se encontró OPENAI_API_KEY en el archivo .env")

client = OpenAI(api_key=api_key)

st.set_page_config(
    page_title="Mi Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Mi Chatbot en Streamlit")
st.caption("Base simple para crear tu propio asistente")

# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    st.header("Configuración")

    system_prompt = st.text_area(
        "Prompt del sistema",
        value="Eres un asistente útil, claro y especializado en programación.",
        height=120
    )

    model_name = st.selectbox(
        "Modelo",
        options=["gpt-4.1-mini", "gpt-4.1", "gpt-5-mini"],
        index=0
    )

    temperature = st.slider(
        "Creatividad",
        min_value=0.0,
        max_value=1.5,
        value=0.7,
        step=0.1
    )

    if st.button("🗑️ Borrar conversación"):
        st.session_state.messages = []
        st.rerun()

# ----------------------------
# Estado de sesión
# ----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ----------------------------
# Mostrar historial
# ----------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ----------------------------
# Entrada del usuario
# ----------------------------
user_prompt = st.chat_input("Escribe tu mensaje...")

if user_prompt:
    # Mostrar mensaje del usuario
    st.session_state.messages.append({
        "role": "user",
        "content": user_prompt
    })

    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Construir contexto
    conversation = [
        {"role": "system", "content": system_prompt}
    ] + st.session_state.messages

    # Generar respuesta
    with st.chat_message("assistant"):
        with st.spinner("Pensando..."):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=conversation,
                    temperature=temperature
                )

                assistant_reply = response.choices[0].message.content
                st.markdown(assistant_reply)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": assistant_reply
                })

            except Exception as e:
                error_msg = f"Error al generar respuesta: {e}"
                st.error(error_msg)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })