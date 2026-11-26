"""Image -> vector ("embedding") using DINOv2.

Two photos of the same product give vectors that point in nearly the same direction, so
recognizer.py can identify a crop by finding the closest reference-photo vector. Used for
both the reference gallery and every crop from a buyer's photo.
"""
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from . import config


class Embedder:
    """Turns an image crop into an L2-normalised vector; similar products → nearby vectors."""

    def __init__(self, model_name: str = config.EMBED_MODEL):
        """Load the DINOv2 image model (downloaded on first use)."""
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval()

    @torch.inference_mode()
    def embed(self, images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
        """Embed images in batches. Returns float32 array (len(images), D), each row unit length.

        Because rows are normalised, a dot product between two rows is their cosine similarity.
        An empty input returns a (0, 1) array.
        """
        vecs = []
        for i in range(0, len(images), batch_size):
            batch = [_square_pad(im.convert("RGB")) for im in images[i : i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt")
            hidden = self.model(**inputs).last_hidden_state
            # CLS token + mean of patch tokens: CLS = global look, mean = texture/colour detail.
            v = torch.cat([hidden[:, 0], hidden[:, 1:].mean(dim=1)], dim=1)
            vecs.append(torch.nn.functional.normalize(v, dim=1).numpy())
        if not vecs:
            return np.zeros((0, 1), dtype=np.float32)
        return np.concatenate(vecs).astype(np.float32)


def _square_pad(im: Image.Image, fill=(255, 255, 255)) -> Image.Image:
    """Pad to a square so the processor's centre-crop doesn't cut off tall bottles."""
    w, h = im.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(im, ((side - w) // 2, (side - h) // 2))
    return canvas
