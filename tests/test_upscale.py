import pytest
import torch
from PIL import Image

from vit_isr.model import ImageSRTransformer
from vit_isr.upscale import blend_window, tile_starts, upscale_image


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


@pytest.mark.parametrize("length", [10, 64, 65, 128, 500])
def test_tiles_cover_every_pixel_and_stay_inside(length):
    starts = tile_starts(length, 64, 16)
    covered = {p for start in starts for p in range(start, start + 64)}
    assert covered >= set(range(length))
    assert starts == sorted(set(starts)) and (length <= 64 or starts[-1] + 64 == length)


def test_blending_leaves_a_flat_colour_flat():
    out = upscale_image(Nearest(), Image.new("RGB", (150, 90), (200, 100, 50)), overlap=16)
    assert out.size == (600, 360)
    assert out.getcolors() == [(600 * 360, (200, 100, 50))]


class TileBrightness(torch.nn.Module):
    """Stand-in model whose output depends on the tile, like a real network's does near its edges."""
    def forward(self, x):
        return x.mean(dim=(1, 2, 3), keepdim=True).expand(-1, 3, 256, 256)


def largest_step(overlap):
    img = Image.linear_gradient("L").rotate(90).crop((0, 0, 160, 64)).convert("RGB")
    row = list(upscale_image(TileBrightness(), img, overlap=overlap).convert("L").crop((0, 0, 640, 1)).tobytes())
    return max(abs(a - b) for a, b in zip(row, row[1:]))


def test_overlap_removes_the_visible_seam():
    assert largest_step(overlap=0) > 20 > 3 >= largest_step(overlap=16)


def test_weights_are_never_zero_and_bad_overlaps_are_refused():
    assert blend_window(64, 16).min() > 0
    with pytest.raises(ValueError, match="overlap"):
        upscale_image(Nearest(), Image.new("RGB", (64, 64)), overlap=40)
