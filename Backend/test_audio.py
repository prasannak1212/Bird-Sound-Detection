from services.audio_service import load_audio, inspect_audio, pad_or_trim

audio, sr = load_audio("data/raw_audio/sample.wav")

info = inspect_audio(audio, sr)
print(info)

audio_fixed = pad_or_trim(audio, sr)
print("Final samples:", len(audio_fixed))
