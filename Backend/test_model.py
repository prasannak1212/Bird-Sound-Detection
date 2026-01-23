# from services.audio_service import load_audio, pad_or_trim
# from services.model_service import run_inference

# audio, sr = load_audio("data/raw_audio/sample.wav")
# audio = pad_or_trim(audio, sr)

# results = run_inference(audio)

# # Show top 10 predictions
# top_results = sorted(results.items(), key=lambda x: x[1], reverse=True)[:10]

# for label, score in top_results:
#     print(f"{label}: {score:.3f}")



from services.audio_service import load_audio, pad_or_trim
from services.model_service import run_inference

audio, sr = load_audio("data/raw_audio/sample.wav")
audio = pad_or_trim(audio, sr)

embeddings = run_inference(audio, sr)

print("Embedding shape:", embeddings.shape)
