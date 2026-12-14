"""Tiled ×4 upscaling: the network works on 64×64 tiles, so the image is padded, cut into tiles, upscaled
tile by tile and cropped back to exactly 4× the original size."""
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image


@torch.no_grad()
def upscale_image(model, pil_img: Image.Image, device: str = "cpu", tile: int = 64, scale: int = 4) -> Image.Image:
    """Return pil_img upscaled ×`scale` by running `model` on tile×tile pieces. None in, None out."""
    if pil_img is None:
        return None
    x = TF.to_tensor(pil_img.convert("RGB")).unsqueeze(0).to(device)   # [1,3,H,W]
    _, _, H, W = x.shape
    pad_h = (tile - H % tile) % tile
    pad_w = (tile - W % tile) % tile
    # "reflect" needs the padding to be smaller than the image; very small images fall back to "replicate"
    mode = "reflect" if pad_h < H and pad_w < W else "replicate"
    x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    _, _, Hp, Wp = x.shape
    out = torch.zeros(1, 3, Hp * scale, Wp * scale, device=device)
    for i in range(0, Hp, tile):
        for j in range(0, Wp, tile):
            tile_in = x[:, :, i:i + tile, j:j + tile]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                tile_out = model(tile_in)
            out[:, :, i * scale:(i + tile) * scale, j * scale:(j + tile) * scale] = tile_out.float()
    out = out[:, :, :H * scale, :W * scale]
    return TF.to_pil_image(out.clamp(0, 1).squeeze(0).cpu())
