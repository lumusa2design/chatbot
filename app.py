import requests
import streamlit as st

OLLAMA_URL = "http://localhost:11434/api/chat"

st.set_page_config(
    page_title="Mi Chatbot Local",
    page_icon="🦙",
    layout="centered"
)

st.title("🦙 Mi Chatbot Local con Llama")
st.caption("Chatbot usando Ollama/Llama en local, sin tokens de OpenAI")

def call_llama(messages, model="llama3:8b", temperature=0.7):
    prompt = ""

    for m in messages:
        if m["role"] == "system":
            prompt += f"Sistema: {m['content']}\n\n"
        elif m["role"] == "user":
            prompt += f"Usuario: {m['content']}\n\n"
        elif m["role"] == "assistant":
            prompt += f"Asistente: {m['content']}\n\n"

    prompt += "Asistente:"

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature
            }
        },
        timeout=120
    )

    response.raise_for_status()
    return response.json()["response"]


with st.sidebar:
    st.header("Configuración")

    system_prompt = st.text_area(
        "Prompt del sistema",
        value="Eres un asistente útil, claro y especializado en programación.",
        height=120
    )

    model_name = st.selectbox(
        "Modelo local",
        options=[
            "llama3",
            "llama3.1",
            "llama3.2",
            "mistral",
            "phi3",
            "llama3:8b"
        ],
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


if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


user_prompt = st.chat_input("Escribe tu mensaje...")

if user_prompt:
    st.session_state.messages.append({
        "role": "user",
        "content": user_prompt
    })

    with st.chat_message("user"):
        st.markdown(user_prompt)

    conversation = [
        {
            "role": "system",
            "content": system_prompt
        }
    ] + st.session_state.messages

    with st.chat_message("assistant"):
        with st.spinner("Pensando..."):
            try:
                assistant_reply = call_llama(
                    messages=conversation,
                    model=model_name,
                    temperature=temperature
                )

                st.markdown(assistant_reply)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": assistant_reply
                })

            except requests.exceptions.ConnectionError:
                error_msg = (
                    "No se pudo conectar con Ollama. "
                    "Asegúrate de que Ollama está abierto y ejecutándose."
                )
                st.error(error_msg)

            except requests.exceptions.HTTPError as e:
                error_msg = f"Error HTTP al llamar a Ollama: {e}"
                st.error(error_msg)

            except KeyError:
                error_msg = (
                    "Ollama respondió, pero el formato de respuesta no era el esperado. "
                    "Comprueba que el modelo existe."
                )
                st.error(error_msg)

            except Exception as e:
                error_msg = f"Error inesperado: {e}"
                st.error(error_msg)