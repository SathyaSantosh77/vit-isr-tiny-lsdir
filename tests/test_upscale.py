import torch
from PIL import Image

from vit_isr.model import ImageSRTransformer
from vit_isr.upscale import upscale_image


def test_output_is_exactly_four_times_the_input():
    out = upscale_image(ImageSRTransformer().eval(), Image.new("RGB", (70, 50)))
    assert out.size == (280, 200)


def test_an_image_smaller_than_the_padding_works():
    out = upscale_image(ImageSRTransformer().eval(), Image.new("RGB", (20, 12)))   # used to fail with reflect padding
    assert out.size == (80, 48)


def test_none_returns_none():
    assert upscale_image(ImageSRTransformer(), None) is None


class Nearest(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.interpolate(x, scale_factor=4, mode="nearest")


def test_tiles_land_in_the_right_place():
    img = Image.new("RGB", (128, 64))
    img.paste((0, 255, 0), (64, 0, 128, 64))
    out = upscale_image(Nearest(), img)
    assert out.getpixel((10, 10)) == (0, 0, 0) and out.getpixel((300, 10)) == (0, 255, 0)
