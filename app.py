import json
import os
import re
import tempfile
import requests
import streamlit as st
from dotenv import load_dotenv

# ----------------------------
# Configuración
# ----------------------------
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)

print("ENV PATH:", env_path)
print("KEY:", os.getenv("ELEVENLABS_API_KEY"))

ELEVEN_API_KEY = os.getenv("ELEVENLABS_API_KEY")
if not ELEVEN_API_KEY:
    raise ValueError("Falta ELEVENLABS_API_KEY en .env")


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3:8b"

ELEVEN_VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"
ELEVEN_MODEL_ID = "eleven_multilingual_v2"

st.set_page_config(
    page_title="Prometeo",
    page_icon="🔥",
    layout="centered"
)

st.title("🔥 Prometeo")
st.caption("Llama local + voz estilo Jarvis")


# ----------------------------
# Prompt
# ----------------------------
def build_prompt(messages):
    prompt = ""

    for m in messages:
        if m["role"] == "system":
            prompt += f"[Sistema]\n{m['content']}\n\n"
        elif m["role"] == "user":
            prompt += f"[Usuario]\n{m['content']}\n\n"
        elif m["role"] == "assistant":
            prompt += f"[Asistente]\n{m['content']}\n\n"

    prompt += "[Asistente]\n"
    return prompt


# ----------------------------
# Ollama streaming
# ----------------------------
def stream_llama(prompt, temperature=0.7):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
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


# ----------------------------
# ElevenLabs TTS
# ----------------------------
def generate_voice_audio(text):
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE_ID}"

    headers = {
        "xi-api-key": ELEVEN_API_KEY,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg"
    }

    payload = {
        "text": text,
        "model_id": ELEVEN_MODEL_ID,
        "voice_settings": {
            "stability": 0.45,
            "similarity_boost": 0.85,
            "style": 0.35,
            "use_speaker_boost": True
        }
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=120
    )

    response.raise_for_status()
    return response.content


def play_voice(text):
    if not text.strip():
        return

    audio_bytes = generate_voice_audio(text)
    st.audio(audio_bytes, format="audio/mp3", autoplay=True)


def split_sentences(text):
    return re.split(r"(?<=[.!?])\s+", text)


# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    st.header("Configuración")

    system_prompt = st.text_area(
        "Prompt del sistema",
        value=(
            "Eres Prometeo, un asistente inteligente, claro, elegante y profesional. "
            "Respondes en español de forma natural, útil y directa."
        ),
        height=140
    )

    temperature = st.slider(
        "Creatividad",
        min_value=0.0,
        max_value=1.5,
        value=0.7,
        step=0.1
    )

    voice_enabled = st.checkbox("🔊 Voz activa", value=True)

    if st.button("🗑️ Reset"):
        st.session_state.messages = []
        st.rerun()


# ----------------------------
# Estado
# ----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


# ----------------------------
# Historial
# ----------------------------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])


# ----------------------------
# Chat
# ----------------------------
user_prompt = st.chat_input("Escribe algo...")

if user_prompt:
    st.session_state.messages.append({
        "role": "user",
        "content": user_prompt
    })

    with st.chat_message("user"):
        st.markdown(user_prompt)

    conversation = [
        {"role": "system", "content": system_prompt}
    ] + st.session_state.messages

    prompt = build_prompt(conversation)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""

        try:
            for token in stream_llama(prompt, temperature):
                full_response += token
                placeholder.markdown(full_response)

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response
            })

            if voice_enabled:
                play_voice(full_response)

        except requests.exceptions.ConnectionError:
            st.error("No se pudo conectar con Ollama o ElevenLabs.")

        except requests.exceptions.HTTPError as e:
            st.error(f"Error HTTP: {e}")

        except Exception as e:
            st.error(f"Error inesperado: {e}")