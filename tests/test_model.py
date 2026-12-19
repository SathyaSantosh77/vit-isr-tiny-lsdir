from pathlib import Path

import pytest
import torch

from vit_isr.model import ImageSRTransformer

CONFIG = Path(__file__).resolve().parents[1] / "config.json"


def test_64_pixels_in_256_out():
    with torch.no_grad():
        out = ImageSRTransformer().eval()(torch.rand(2, 3, 64, 64))
    assert out.shape == (2, 3, 256, 256)


def test_parameter_count_is_about_786k():
    params = sum(p.numel() for p in ImageSRTransformer().parameters())
    assert 700_000 < params < 850_000


def test_config_json_builds_the_same_network():
    a, b = ImageSRTransformer(), ImageSRTransformer.from_config(CONFIG)
    assert [t.shape for t in a.state_dict().values()] == [t.shape for t in b.state_dict().values()]


def test_a_patch_size_the_head_cannot_undo_is_refused():
    with pytest.raises(ValueError, match="patch_size must be 2"):
        ImageSRTransformer(patch_size=4)
