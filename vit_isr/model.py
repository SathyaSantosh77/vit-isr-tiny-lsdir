"""ViT-ISR-Tiny model: patch embedding, multi-head self-attention, pre-norm blocks, PixelShuffle head."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels = 3, embed_dim = 64, patch_size = 2, img_size = 64):
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        num_patches = (img_size // patch_size)**2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))


    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2)
        x = x.transpose(1,2)
        x = x + self.pos_embed

        return x



class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim = 64, num_heads = 4):
        super().__init__()
        assert embed_dim % num_heads == 0, f"embed_dim {embed_dim} must be divisible by number of heads {num_heads}"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

    
    def forward(self, x):
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        B,N,D = q.shape
        q = q.reshape(B, N, self.num_heads, self.head_dim)
        k = k.reshape(B, N, self.num_heads, self.head_dim)
        v = v.reshape(B, N, self.num_heads, self.head_dim)
        q = q.transpose(1,2)
        k = k.transpose(1,2)
        v = v.transpose(1,2)

        scores = q @ k.transpose(2,3)
        scores = scores / (math.sqrt(self.head_dim))
        weights = F.softmax(scores, dim = -1)
        output = weights @ v
        output = output.transpose(1,2)
        output = output.contiguous()
        output = output.reshape(B,N, self.embed_dim)
        return output



class TransformerBlock(nn.Module):
    def __init__(self, embed_dim = 64,num_heads = 4):
        super().__init__()
        self.embed_dim = embed_dim
        hidden_dim = 4 * embed_dim 
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads)
        self.mlp = nn.Sequential(
                                    nn.Linear(embed_dim, hidden_dim),
                                    nn.GELU(),
                                    nn.Linear(hidden_dim, embed_dim),                                   
                                )
        
    
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x



class ImageSRTransformer(nn.Module):
    def __init__(self, embed_dim = 64, num_heads = 4, depth = 6, patch_size = 2, img_size = 64):
        super().__init__()
        if patch_size != 2:
            raise ValueError("patch_size must be 2: the head enlarges the token grid ×8, which is ×4 only then")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.depth = depth
        self.grid_size = img_size // patch_size
        self.patch_size = patch_size
        self.img_size = img_size
        self.patch_embed = PatchEmbedding(embed_dim = embed_dim , patch_size = patch_size, img_size = img_size)
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads) for _ in range(depth)
        ])
        self.head = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.Conv2d(embed_dim, embed_dim * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.Conv2d(embed_dim, embed_dim * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.Conv2d(embed_dim, 3, 3, padding=1)
        )

    
    @classmethod
    def from_config(cls, path="config.json"):
        """Build the network from the architecture settings in config.json."""
        import json
        with open(path, encoding="utf-8") as f:
            c = json.load(f)
        return cls(embed_dim=c["embed_dim"], num_heads=c["num_heads"], depth=c["depth"],
                   patch_size=c["patch_size"], img_size=c["img_size"])

    def forward(self, x):
        x = self.patch_embed(x)
        for block in self.blocks:
            x = block(x)
        B, N, D = x.shape
        x = x.transpose(1,2)
        x = x.contiguous()
        x = x.reshape(B,D, self.grid_size, self.grid_size)
        x = self.head(x)
        return x
