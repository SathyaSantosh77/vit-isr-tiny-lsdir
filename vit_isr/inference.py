"""Loading the trained checkpoint: a local sr_best.pt if present, otherwise a cached download from the Hub."""
import os

import torch

from .model import ImageSRTransformer

WEIGHTS = "sr_best.pt"
HUB_REPO = "Sathya77/ViT-ISR-Tiny-LSDIR"


def load_model(path: str = WEIGHTS, device: str = "cpu") -> ImageSRTransformer:
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(HUB_REPO, WEIGHTS)
    # weights_only: never run code hidden in a downloaded file
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = ImageSRTransformer().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()
