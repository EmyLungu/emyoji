from __future__ import annotations
import torch
from torch import nn


class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class Encoder(nn.Module):
    def __init__(
        self, in_channels: int, base: int, latent_channels: int
    ) -> None:
        super().__init__()

        c1, c2, c3 = base, base * 2, base * 4
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, c1, 4, 2, 1),
            nn.GroupNorm(8, c1),
            nn.SiLU(),
            nn.Conv2d(c1, c2, 4, 2, 1),
            nn.GroupNorm(8, c2),
            nn.SiLU(),
            nn.Conv2d(c2, c3, 4, 2, 1),
            nn.GroupNorm(8, c3),
            nn.SiLU(),
            ResBlock(c3, c3),
        )
        self.head = nn.Conv2d(c3, latent_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x))


class Decoder(nn.Module):
    def __init__(
        self, out_channels: int, base: int, latent_channels: int
    ) -> None:
        super().__init__()

        c1, c2, c3 = base, base * 2, base * 4
        self.head = nn.Conv2d(latent_channels, c3, 1)
        self.res = ResBlock(c3, c3)
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c3, c2, 3, padding=1),
            nn.GroupNorm(8, c2),
            nn.SiLU(),
        )
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c2, c1, 3, padding=1),
            nn.GroupNorm(8, c1),
            nn.SiLU(),
        )
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c1, c1, 3, padding=1),
            nn.GroupNorm(8, c1),
            nn.SiLU(),
        )
        self.out = nn.Conv2d(c1, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.res(self.head(x))
        h = self.up1(h)
        h = self.up2(h)
        h = self.up3(h)
        return nn.functional.tanh(self.out(h))


class Autoencoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        base: int,
        latent_channels: int,
    ) -> None:
        super().__init__()

        self.encoder = Encoder(in_channels, base, latent_channels)
        self.decoder = Decoder(in_channels, base, latent_channels)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z
