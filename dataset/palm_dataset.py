from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


class PalmManifestDataset(Dataset):

    def __init__(
        self,
        csv_path: str,
        transform=None,
        transform_view2=None,
        root_dir: Optional[str] = None,
        path_column: str = "image_path",
        label_column: str = "label",
        train_mode: bool = False,
        only_label: Optional[int] = None,
    ):
        self.csv_path = Path(csv_path)
        self.root_dir = Path(root_dir) if root_dir else None
        self.path_column = path_column
        self.label_column = label_column
        self.transform = transform
        self.transform_view2 = transform_view2 if transform_view2 is not None else transform
        self.train_mode = train_mode

        df = pd.read_csv(self.csv_path)
        if path_column not in df.columns:
            raise ValueError(f"CSV must contain column '{path_column}'.")
        if only_label is not None and label_column in df.columns:
            df = df[df[label_column] == only_label].reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(f"No samples found in {csv_path} after filtering.")
        self.df = df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_path(self, p: str) -> Path:
        path = Path(str(p))
        if path.is_absolute() or self.root_dir is None:
            return path
        return self.root_dir / path

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self._resolve_path(row[self.path_column])
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Warning: Corrupted image at {img_path}. Falling back to blank.")
            image = Image.new("RGB", (224, 224), (0, 0, 0))

        item_id = str(row["id"]) if "id" in self.df.columns else str(idx)
        attack_type = str(row["attack_type"]) if "attack_type" in self.df.columns else "unknown"

        if self.train_mode:
            x1 = self.transform(image) if self.transform is not None else image
            x2 = self.transform_view2(image) if self.transform_view2 is not None else x1
            return {
                "image": x1,
                "image_aug": x2,
                "path": str(img_path),
                "id": item_id,
                "attack_type": attack_type
            }

        x = self.transform(image) if self.transform is not None else image
        label = -1
        if self.label_column in self.df.columns:
            label = int(row[self.label_column])
        return {
            "image": x,
            "label": torch.tensor(label, dtype=torch.long),
            "path": str(img_path),
            "id": item_id,
            "attack_type": attack_type
        }
