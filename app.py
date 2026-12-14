"""Gradio demo for ViT-ISR-Tiny, a 786K-parameter Vision Transformer for ×4 image super-resolution (LSDIR).

Pipeline: 2×2 patch embedding -> 6 pre-norm transformer blocks -> reshape to a grid -> 3 PixelShuffle ×2 stages.
The checkpoint is read from `sr_best.pt` if present, otherwise downloaded from the Hugging Face Hub.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
import math
import gradio as gr
import os

from vit_isr.model import ImageSRTransformer
from vit_isr.upscale import upscale_image




device = "cuda" if torch.cuda.is_available() else "cpu"
model = ImageSRTransformer().to(device)
WEIGHTS = "sr_best.pt"
if not os.path.exists(WEIGHTS):
    # the checkpoint lives on Hugging Face, not in git
    from huggingface_hub import hf_hub_download
    WEIGHTS = hf_hub_download("Sathya77/ViT-ISR-Tiny-LSDIR", WEIGHTS)
checkpoint = torch.load(WEIGHTS, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


def upscale(pil_img, tile=64, scale=4):
    return upscale_image(model, pil_img, device=device, tile=tile, scale=scale)




with gr.Blocks(title="ViT-SR") as demo:
    gr.Markdown("""
    # ViT-SR: Vision Transformer for ×4 Super-Resolution
    **Built from scratch in PyTorch** — no pretrained weights, no existing repos.  
    Trained on LSDIR (76,716 images) · ~786K params · Test PSNR: 23.30 dB
    """)

    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="pil", label="Low-Resolution Input")
            submit_btn = gr.Button("Super-Resolve ×4", variant="primary")
        with gr.Column():
            output_img = gr.Image(type="pil", label="Super-Resolved Output")

    gr.Markdown("""
    ### How it works
    The model uses a Vision Transformer architecture: images are split into 2×2 patches,  
    embedded into 64-dim tokens, processed through 6 transformer blocks with 4-head attention,  
    then reconstructed at 4× resolution via PixelShuffle upsampling.
    
    ### Notes
    - Upload a **low-resolution image** (ideally a bicubic-downscaled version of a sharp photo)
    - The model tiles large inputs into 64×64 patches and stitches the output
    - This is a from-scratch baseline; a larger model improves PSNR
    """)

    gr.Examples(
        examples=[
            ["samples/1.png"],
            ["samples/2.png"],
            ["samples/3.png"],
            ["samples/4.png"],
            ["samples/5.png"],
        ],
        inputs=input_img,
        outputs=output_img,
        fn=upscale,
        cache_examples=False,
        label="Example inputs (click to try)"
    )

    submit_btn.click(fn=upscale, inputs=input_img, outputs=output_img)

if __name__ == "__main__":
    demo.launch(
    allowed_paths=["/app"],
    theme=gr.themes.Soft()
)
