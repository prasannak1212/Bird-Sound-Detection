import torch
from torchvggish import vggish, vggish_input

# Load pretrained VGGish model
model = vggish()
model.eval()


def run_inference(audio_np, sr=16000):
    """
    Run audio inference using pretrained VGGish.
    Returns embeddings.
    """

    examples = vggish_input.waveform_to_examples(audio_np, sr)

    # ✅ Ensure torch tensor (safe handling)
    if not isinstance(examples, torch.Tensor):
        examples = torch.from_numpy(examples)

    with torch.no_grad():
        embeddings = model(examples)

    return embeddings