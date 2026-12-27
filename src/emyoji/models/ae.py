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
        self,
        in_channels: int,
        base: int,
        latent_channels: int,
        downsample: int,
    ) -> None:
        super().__init__()
        if downsample < 1:
            raise ValueError("downsample must be >= 1")

        c_out = base * 4
        layers: list[nn.Module] = []
        ch = in_channels
        for i in range(downsample):
            out_ch = base * (2**i)
            layers += [
                nn.Conv2d(ch, out_ch, 4, 2, 1),
                nn.GroupNorm(8, out_ch),
                nn.SiLU(),
            ]
            ch = out_ch

        if ch != c_out:
            layers += [
                nn.Conv2d(ch, c_out, 3, padding=1),
                nn.GroupNorm(8, c_out),
                nn.SiLU(),
            ]

        layers.append(ResBlock(c_out, c_out))
        self.net = nn.Sequential(*layers)
        self.head = nn.Conv2d(c_out, latent_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x))


class Decoder(nn.Module):
    def __init__(
        self,
        out_channels: int,
        base: int,
        latent_channels: int,
        downsample: int,
    ) -> None:
        super().__init__()
        if downsample < 1:
            raise ValueError("downsample must be >= 1")

        c_out = base * 4
        self.head = nn.Conv2d(latent_channels, c_out, 1)
        self.res = ResBlock(c_out, c_out)

        blocks: list[nn.Module] = []
        ch = c_out
        for _ in range(downsample):
            out_ch = max(base, ch // 2)
            blocks.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(ch, out_ch, 3, padding=1),
                    nn.GroupNorm(8, out_ch),
                    nn.SiLU(),
                )
            )
            ch = out_ch

        self.ups = nn.Sequential(*blocks)
        self.out = nn.Conv2d(ch, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.res(self.head(x))
        h = self.ups(h)
        return nn.functional.tanh(self.out(h))


class Autoencoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        base: int,
        latent_channels: int,
        downsample: int,
    ) -> None:
        super().__init__()

        self.encoder = Encoder(in_channels, base, latent_channels, downsample)
        self.decoder = Decoder(in_channels, base, latent_channels, downsample)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z
