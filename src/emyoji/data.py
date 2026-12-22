import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


class EmojiDataset(Dataset):
    def __init__(
        self, split: str = "train", data_dir: str | Path = "data/processed"
    ) -> None:
        super().__init__()

        data_dir = Path(data_dir)
        images = torch.load(data_dir / "images_64.pt", weights_only=True)
        split_data = json.loads((data_dir / "split.json").read_text())
        if split not in ("train", "val"):
            raise ValueError(f"Unknown split: {split!r}")

        self.images = images[split_data[split]]  # uint8 [N, 3, 64, 64]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.images[idx].float() / 127.5 - 1.0
