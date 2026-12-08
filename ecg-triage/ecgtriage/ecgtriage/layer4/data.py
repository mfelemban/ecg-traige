"""Image dataset, train-time renderer augmentation and source-balanced sampling for the CNN."""
from __future__ import annotations

import io
import random

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFilter
from torch.utils.data import Dataset

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class RendererAug:
    """Train-time renderer augmentation: synthetic grid overlay (random colour/pitch/width), paper tint,
    colour/contrast jitter, blur, grayscale, perspective, small rotation and JPEG compression."""

    def __init__(self, p_grid=0.4, p_jpeg=0.5, p_persp=0.3):
        self.p_grid, self.p_jpeg, self.p_persp = p_grid, p_jpeg, p_persp
        self.jitter = T.ColorJitter(0.3, 0.3, 0.3, 0.05)
        self.persp = T.RandomPerspective(distortion_scale=0.12, p=1.0, fill=255)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p_grid:
            w, h = img.size
            grid = Image.new("RGB", img.size, (255, 255, 255))
            d = ImageDraw.Draw(grid)
            col = tuple(int(c) for c in np.random.randint(150, 255, 3))
            step = random.choice([4, 5, 6, 8, 10, 12, 20, 25, 30])
            lw = random.choice([1, 1, 2])
            for x in range(0, w, step):
                d.line([(x, 0), (x, h)], fill=col, width=lw)
            for y in range(0, h, step):
                d.line([(0, y), (w, y)], fill=col, width=lw)
            img = Image.fromarray(np.minimum(np.asarray(img), np.asarray(grid)))
        if random.random() < 0.5:
            tint = np.random.uniform(0.85, 1.0, 3)
            img = Image.fromarray((np.asarray(img) * tint).clip(0, 255).astype(np.uint8))
        img = self.jitter(img)
        if random.random() < 0.3:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))
        if random.random() < 0.2:
            img = img.convert("L").convert("RGB")
        if random.random() < self.p_persp:
            img = self.persp(img)
        if random.random() < 0.3:
            img = img.rotate(random.uniform(-3, 3), fillcolor=(255, 255, 255))
        if random.random() < self.p_jpeg:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=random.randint(20, 90))
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        return img


class ECGImages(Dataset):
    def __init__(self, df: pd.DataFrame, Y: np.ndarray, h: int, w: int, aug=None):
        self.paths = df.image_path.tolist()
        self.Y = Y.astype(np.float32)
        self.aug = aug
        self.tf = T.Compose([T.Resize((h, w), antialias=True), T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.aug:
            img = self.aug(img)
        return self.tf(img), torch.from_numpy(self.Y[i]), i


def source_weights(df: pd.DataFrame, share: dict) -> np.ndarray:
    """Per-image sampling weights so that each source contributes in proportion to `share`."""
    cnt = df.source.value_counts()
    w = df.source.map(lambda s: share.get(s, 1.0) / cnt[s]).to_numpy(float)
    return w / w.sum()


def select(manifest: pd.DataFrame, split: str, sources: list[str], variants: dict) -> pd.DataFrame:
    m = manifest[(manifest.split == split) & manifest.source.isin(sources)]
    keep = np.zeros(len(m), bool)
    for s, vs in variants.items():
        keep |= ((m.source == s) & m.variant.isin(vs)).values
    return m[keep].reset_index(drop=True)
