import os
import queue
import tempfile
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
CHANNELS = 1
DURATION = 5  # segundos
MODEL_SIZE = "base"   # prueba también: tiny, small

audio_queue = queue.Queue()


def audio_callback(indata, frames, time, status):
    if status:
        print(f"[WARN] {status}")
    audio_queue.put(indata.copy())


def record_audio(duration=DURATION, sample_rate=SAMPLE_RATE):
    print("🎤 Grabando...")
    chunks = []

    with sd.InputStream(
        samplerate=sample_rate,
        channels=CHANNELS,
        dtype="float32",
        callback=audio_callback
    ):
        num_blocks = int(duration * 10) 
        for _ in range(num_blocks):
            chunk = audio_queue.get()
            chunks.append(chunk)

    audio = np.concatenate(chunks, axis=0)
    return audio


def save_wav(audio, sample_rate=SAMPLE_RATE):
    audio_int16 = np.int16(audio * 32767)
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    write(temp_file.name, sample_rate, audio_int16)
    return temp_file.name


def transcribe_audio(file_path):
    print("🧠 Cargando modelo...")
    model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")

    print("✍️ Transcribiendo...")
    segments, info = model.transcribe(
        file_path,
        language="es",
        vad_filter=True
    )

    text = " ".join(segment.text.strip() for segment in segments)
    return text, info


def main():
    print("Pulsa Enter y habla durante 5 segundos.")
    input()

    audio = record_audio()
    wav_path = save_wav(audio)

    try:
        text, info = transcribe_audio(wav_path)
        print("\n===== RESULTADO =====")
        print(text if text else "[No se detectó voz]")
        print("=====================")
        print(f"Idioma detectado: {info.language}")
        print(f"Probabilidad idioma: {info.language_probability:.3f}")
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


if __name__ == "__main__":
    main()