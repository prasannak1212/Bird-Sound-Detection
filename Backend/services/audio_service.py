import librosa
import numpy as np

TARGET_SAMPLE_RATE = 16000
TARGET_DURATION = 5

def load_audio(filepath: str):
    audio, sr = librosa.load(filepath, sr=TARGET_SAMPLE_RATE, mono=True)
    return audio, sr

def inspect_audio(audio: np.ndarray, sr: int):
    duration = len(audio)/sr
    return ({"sample_rate": sr, "duration_seconds": round(duration, 2), "num_samples": len(audio)})

def pad_or_trim(audio: np.ndarray, sr:int):
    target_length = TARGET_DURATION*sr

    if len(audio)>target_length:
        audio = audio[:target_length]
    else:
        padding = target_length - len(audio)
        audio = np.pad(audio, (0, padding), mode="constant")

    return audio


import librosa.display
import matplotlib.pyplot as plt

N_MELS = 128


def generate_mel_spectrogram(audio, sr):
    """
    Convert audio waveform into a Mel spectrogram (log-scaled).
    """
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=N_MELS,
        fmax=sr // 2
    )

    # Convert to log scale (dB)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    return mel_spec_db

def plot_spectrogram(mel_spec_db, sr):
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(
        mel_spec_db,
        sr=sr,
        x_axis="time",
        y_axis="mel"
    )
    plt.colorbar(format="%+2.0f dB")
    plt.title("Mel Spectrogram")
    plt.tight_layout()
    plt.show()

