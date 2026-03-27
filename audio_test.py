import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write

SAMPLE_RATE = 16000
DURATION = 5
CHANNELS = 1

print("Dispositivos de audio:")
print(sd.query_devices())

print("Grabando 5 segundos...")
audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    dtype="float32"
)

sd.wait()

print("Grabación terminada.")
print("Máximo volumen detectado:", np.max(np.abs(audio)))

audio_int16 = np.int16(audio * 32767)
write("prueba_micro.wav", SAMPLE_RATE, audio_int16)

print("Archivo guardado como prueba_micro.wav")