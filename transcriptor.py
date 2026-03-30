import os
import tempfile
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write
from faster_whisper import WhisperModel

DEVICE_ID = 19
DURATION = 10
CHANNELS = 1
MODEL_SIZE = "medium"


def get_sample_rate(device_id):
    device_info = sd.query_devices(device_id)
    print("🎙️ Dispositivo usado:")
    print(device_info)

    return int(device_info["default_samplerate"])


def record_audio(duration=DURATION, device_id=DEVICE_ID):
    sample_rate = get_sample_rate(device_id)

    print(f"🎤 Grabando durante {duration} segundos...")
    print(f"Frecuencia usada: {sample_rate} Hz")

    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=CHANNELS,
        dtype="float32",
        device=device_id
    )

    sd.wait()

    volume = np.max(np.abs(audio))
    print(f"🔊 Volumen máximo detectado: {volume}")

    if volume < 0.001:
        print("⚠️ No parece haber entrado audio. Revisa micro/permisos/dispositivo.")

    return audio, sample_rate


def save_wav(audio, sample_rate):
    audio = np.clip(audio, -1.0, 1.0)
    audio_int16 = np.int16(audio * 32767)

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    write(temp_file.name, sample_rate, audio_int16)

    return temp_file.name


def transcribe_audio(file_path):
    print("🧠 Cargando modelo Whisper...")
    model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")

    print("✍️ Transcribiendo...")
    segments, info = model.transcribe(
    file_path,
    language="es",
    vad_filter=False,
    beam_size=5,
    best_of=5,
    temperature=0.0,
    condition_on_previous_text=True
    )

    text = " ".join(segment.text.strip() for segment in segments)

    return text, info


def main():
    print("Pulsa Enter y habla durante 5 segundos.")
    input()

    audio, sample_rate = record_audio()
    wav_path = save_wav(audio, sample_rate)

    print(f"📁 Audio temporal guardado en: {wav_path}")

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