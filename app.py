import json
import requests
import streamlit as st
import pyttsx3

def speak_text(text):
    engine = pyttsx3.init()
    engine.setProperty("rate", 170)
    engine.setProperty("volume", 1.0)
    engine.say(text)
    engine.runAndWait()

OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
MODEL_DEFAULT = "llama3:8b"

st.set_page_config(
    page_title="Mi Chatbot Local",
    page_icon="🦙",
    layout="centered"
)

st.title("🦙 Mi Chatbot Local con Llama")
st.caption("Chatbot local usando Ollama/Llama sin tokens de OpenAI")


# ----------------------------
# Construcción del prompt
# ----------------------------
def build_prompt(messages):
    prompt = ""

    for m in messages:
        role = m["role"]
        content = m["content"]

        if role == "system":
            prompt += f"[Sistema]\n{content}\n\n"
        elif role == "user":
            prompt += f"[Usuario]\n{content}\n\n"
        elif role == "assistant":
            prompt += f"[Asistente]\n{content}\n\n"

    prompt += "[Asistente]\n"
    return prompt


def stream_llama(prompt, model=MODEL_DEFAULT, temperature=0.7):
    response = requests.post(
        OLLAMA_GENERATE_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": temperature
            }
        },
        stream=True,
        timeout=120
    )

    response.raise_for_status()

    for line in response.iter_lines():
        if line:
            data = json.loads(line.decode("utf-8"))
            yield data.get("response", "")

with st.sidebar:
    st.header("Configuración")

    system_prompt = st.text_area(
        "Prompt del sistema",
        value="Eres un asistente útil, claro y especializado en programación. Responde en español.",
        height=140
    )

    model_name = st.selectbox(
        "Modelo local",
        options=[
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

    prompt = build_prompt(conversation)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""

        try:
            for token in stream_llama(
                prompt=prompt,
                model=model_name,
                temperature=temperature
            ):
                full_response += token
                placeholder.markdown(full_response)

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response
            })

            speak_text(full_response)

        except requests.exceptions.ConnectionError:
            st.error("No se pudo conectar con Ollama. Comprueba que Ollama está abierto.")

        except requests.exceptions.HTTPError as e:
            st.error(f"Error HTTP al llamar a Ollama: {e}")

        except Exception as e:
            st.error(f"Error inesperado: {e}")