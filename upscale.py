"""Upscale an image ×4 with ViT-ISR-Tiny.

Usage:
    python upscale.py input.png output.png [--device cuda]
"""
import argparse

import torch
from PIL import Image, ImageOps

from vit_isr.inference import load_model
from vit_isr.upscale import upscale_image


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--overlap", type=int, default=16,
                        help="input pixels shared by neighbouring tiles; 0 is faster but can show seams")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    image = ImageOps.exif_transpose(Image.open(args.input))     # phone photos store their rotation separately
    result = upscale_image(load_model(device=args.device), image, device=args.device, overlap=args.overlap)
    result.save(args.output)
    print(f"{image.size[0]}×{image.size[1]} → {result.size[0]}×{result.size[1]}: saved {args.output}")


if __name__ == "__main__":
    main()
