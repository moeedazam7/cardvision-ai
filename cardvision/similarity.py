"""Visual similarity search with pretrained CLIP image embeddings (open_clip).

The model (ViT-B-32, OpenAI weights) is used frozen; nothing is trained or
fine-tuned here. Reference images are embedded once and cached to an .npz
file keyed by file name and modification time. Search is cosine similarity on
L2-normalised embeddings.

Similarity is a retrieval aid ("which reference card does this look like?"),
**not** authentication: a high score says nothing about whether a card is
genuine, and counterfeits are by design visually similar.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

MODEL_NAME, PRETRAINED = "ViT-B-32", "openai"
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass
class Match:
    path: str
    name: str
    similarity: float


@lru_cache(maxsize=1)
def _model():
    import open_clip
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    model.eval()
    return model, preprocess


def embed(images_bgr: list[np.ndarray]) -> np.ndarray:
    import torch
    from PIL import Image
    model, preprocess = _model()
    batch = torch.stack([preprocess(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))) for im in images_bgr])
    with torch.no_grad():
        f = model.encode_image(batch).float().numpy()
    return f / np.linalg.norm(f, axis=1, keepdims=True)


class ReferenceIndex:
    def __init__(self, ref_dir: str | Path, cache: str | Path | None = None):
        self.dir = Path(ref_dir)
        self.cache = Path(cache) if cache else self.dir / "embeddings.npz"
        self.paths: list[str] = []
        self.emb = np.zeros((0, 512), np.float32)

    def _files(self) -> list[Path]:
        return sorted(p for p in self.dir.iterdir() if p.suffix.lower() in IMG_EXT)

    def build(self) -> "ReferenceIndex":
        files = self._files()
        key = [f"{p.name}:{int(p.stat().st_mtime)}" for p in files]
        if self.cache.exists():
            z = np.load(self.cache, allow_pickle=False)
            if list(z["keys"]) == key:
                self.paths, self.emb = [str(p) for p in files], z["emb"]
                return self
        embs = []
        for i in range(0, len(files), 16):
            embs.append(embed([cv2.imread(str(p)) for p in files[i:i + 16]]))
        self.emb = np.concatenate(embs) if embs else np.zeros((0, 512), np.float32)
        self.paths = [str(p) for p in files]
        np.savez(self.cache, keys=np.array(key), emb=self.emb)
        return self

    def search(self, card_bgr: np.ndarray, k: int = 5) -> list[Match]:
        if not self.paths:
            return []
        q = embed([card_bgr])[0]
        sims = self.emb @ q
        order = np.argsort(-sims)[:k]
        return [Match(self.paths[i], Path(self.paths[i]).stem, float(sims[i])) for i in order]
