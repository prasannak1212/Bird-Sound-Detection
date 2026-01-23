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