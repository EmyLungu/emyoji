import torch
from torch import nn
from torch.nn import functional as F

from emyoji.models.emb import TimeEmbedding


class ResBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, time_dim: int
    ) -> None:
        super().__init__()

        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )
        self.act = nn.SiLU()

        self.time_proj = nn.Linear(time_dim, out_channels)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = h + self.time_proj(self.act(t_emb))[:, :, None, None]
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.skip(x)


class SmallUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        base: int = 64,
        time_dim: int = 512,
    ) -> None:
        super().__init__()

        self.time_embed = TimeEmbedding(dim=128, hidden_dim=time_dim)
        self.stem = nn.Conv2d(in_channels, base, 3, padding=1)

        self.d1 = ResBlock(base, base, time_dim)
        self.down1 = nn.Conv2d(base, base, 3, stride=2, padding=1)

        self.d2 = ResBlock(base, base * 2, time_dim)
        self.down2 = nn.Conv2d(base * 2, base * 2, 3, stride=2, padding=1)

        self.mid1 = ResBlock(base * 2, base * 4, time_dim)
        self.mid2 = ResBlock(base * 4, base * 4, time_dim)

        self.up1 = nn.Conv2d(base * 4, base * 2, 3, padding=1)
        self.u1 = ResBlock(base * 4, base * 2, time_dim)

        self.up2 = nn.Conv2d(base * 2, base, 3, padding=1)
        self.u2 = ResBlock(base * 2, base, time_dim)

        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv2d(base, out_channels, 3, padding=1)
        self.act = nn.SiLU()

        with torch.no_grad():
            nn.init.zeros_(self.out_conv.weight)
            if self.out_conv.bias is not None:
                nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t)
        h = self.stem(x)

        h1 = self.d1(h, t_emb)
        h = self.down1(h1)

        h2 = self.d2(h, t_emb)
        h = self.down2(h2)

        h = self.mid1(h, t_emb)
        h = self.mid2(h, t_emb)

        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.up1(h)
        h = torch.cat([h, h2], dim=1)
        h = self.u1(h, t_emb)

        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.up2(h)
        h = torch.cat([h, h1], dim=1)
        h = self.u2(h, t_emb)

        h = self.act(self.out_norm(h))
        return self.out_conv(h)
