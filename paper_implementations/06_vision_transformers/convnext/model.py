"""ConvNeXt (Liu et al. 2022)."""
from __future__ import annotations
import torch
import torch.nn as nn

try:
    from .config import Config, get_config
except ImportError:
    from config import Config, get_config


class ConvNeXtBlock(nn.Module):
    """depthwise 7x7 conv -> LayerNorm -> 1x1 expand -> GELU -> 1x1 project -> LayerScale -> residual."""
    def __init__(self, dim: int, layer_scale_init: float = 1e-6, mlp_ratio: int = 4):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, dim * mlp_ratio)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(dim * mlp_ratio, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim)) if layer_scale_init > 0 else None

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # channels last
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = x * self.gamma
        x = x.permute(0, 3, 1, 2)
        return residual + x


class ConvNeXt(nn.Module):
    def __init__(self, image_size: int = 32, in_channels: int = 3, num_classes: int = 10,
                 dims=(16, 32), depths=(1, 1)):
        super().__init__()
        self.stem_conv = nn.Conv2d(in_channels, dims[0], 4, 4)
        self.stem_norm = nn.LayerNorm(dims[0])
        stages = []
        cur = dims[0]
        for i, (d_dim, depth) in enumerate(zip(dims, depths)):
            if i > 0:
                stages.append(nn.Sequential(
                    nn.LayerNorm(cur), nn.Conv2d(cur, d_dim, 2, 2)))
                cur = d_dim
            stages.append(nn.Sequential(*[ConvNeXtBlock(cur) for _ in range(depth)]))
        self.stages = nn.ModuleList(stages)
        self.norm = nn.LayerNorm(cur)
        self.head = nn.Linear(cur, num_classes)

    def forward(self, x):
        x = self.stem_conv(x)
        x = self.stem_norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        for stage in self.stages:
            if isinstance(stage, nn.Sequential) and isinstance(stage[0], nn.LayerNorm):
                # downsample path: LN on channels-last then conv
                x = stage[0](x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                x = stage[1](x)
            else:
                x = stage(x)
        x = x.mean(dim=(2, 3))
        return self.head(self.norm(x))


def build_model(config: Config = None) -> ConvNeXt:
    if config is None:
        config = get_config("smoke")
    kw = config.model_kwargs
    return ConvNeXt(image_size=kw.get("image_size", 32),
                    num_classes=kw.get("num_classes", 10),
                    dims=kw.get("dims", (16, 32)),
                    depths=kw.get("depths", (1, 1)))


if __name__ == "__main__":
    m = build_model(get_config("smoke"))
    print("ConvNeXt:", m(torch.randn(2, 3, 32, 32)).shape)
