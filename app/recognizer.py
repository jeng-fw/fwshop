"""Match crops against a gallery of reference photos (nearest neighbour on embeddings).

Adding a new product = put photos in data/refs/<id>/ and rebuild. No training.

The Gallery holds one vector per (reference photo x augmentation). Building it embeds every
photo, so the result is cached in data/gallery.npz and reused while the photos, the embedding
model and PREPROC_VERSION are unchanged. Photos added/removed at runtime (HR, approved
corrections) are applied to the live gallery with add()/remove() instead of a full rebuild.
"""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from . import config

# File types treated as reference photos.
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
# Bump when reference-photo preprocessing changes so the cached gallery is rebuilt.
PREPROC_VERSION = "3"


def trim_background(im: Image.Image, tol: int = 18, min_keep: float = 0.05) -> Image.Image:
    """Cut away the plain border around a product (catalog photos are mostly white margin).

    The border colour is taken from the four corners; anything differing by more than `tol`
    counts as product. Photos without a plain border (e.g. real-world crops) come back unchanged.
    """
    rgb = im.convert("RGB")
    arr = np.asarray(rgb, dtype=np.int16)
    h, w, _ = arr.shape
    corners = np.stack([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]])
    if np.abs(corners - corners.mean(0)).max() > tol:
        return rgb  # corners disagree → no uniform background to trim
    diff = np.abs(arr - corners.mean(0)).max(axis=2) > tol
    ys, xs = np.nonzero(diff)
    if len(xs) == 0:
        return rgb
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    if (x1 - x0) < w * min_keep or (y1 - y0) < h * min_keep:
        return rgb  # only specks differ; trimming would keep noise
    # Keep a small margin, like a detector box with padding.
    px, py = int((x1 - x0) * 0.03), int((y1 - y0) * 0.03)
    return rgb.crop((max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)))


def _augment(im: Image.Image) -> list[Image.Image]:
    """A few cheap variations so a single catalog photo still matches a real-world shot."""
    im = im.convert("RGB")
    w, h = im.size
    out = [im, ImageOps.mirror(im)]
    out.append(im.rotate(90, expand=True))
    out.append(im.rotate(-90, expand=True))
    out.append(ImageEnhance.Brightness(im).enhance(0.7))
    out.append(ImageEnhance.Contrast(im).enhance(1.3))
    # A tighter crop mimics a product that fills less of its catalog frame.
    out.append(im.crop((int(w * 0.1), int(h * 0.1), int(w * 0.9), int(h * 0.9))))
    return out


def _refs_fingerprint(refs_dir: Path) -> str:
    """Hash of every reference photo's path, size and mtime: changes when any photo is added/edited/removed."""
    h = hashlib.sha1()
    for p in sorted(refs_dir.rglob("*")):
        if p.suffix.lower() in IMG_EXT:
            st = p.stat()
            h.update(f"{p.relative_to(refs_dir)}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()


class Gallery:
    """All reference-photo vectors with the product id (label) and file (source) of each."""

    def __init__(self, vectors: np.ndarray, labels: np.ndarray, sources: np.ndarray | None = None):
        """Wrap parallel arrays. `sources` may be omitted (old caches / tests) -> empty strings."""
        self.vectors = vectors   # (N, D) normalised
        self.labels = labels     # (N,) product ids
        # (N,) "pid/filename" each vector came from, so one photo can be removed later.
        self.sources = sources if sources is not None else np.array([""] * len(labels), dtype="<U128")

    @property
    def product_ids(self) -> set[str]:
        """Ids of products that have at least one reference vector."""
        return set(self.labels.tolist())

    def add(self, vectors: np.ndarray, product_id: str, source: str):
        """Append vectors for one new photo (all its augmentations) in memory; the cache is not touched."""
        n = len(vectors)
        if len(self.labels) == 0:
            self.vectors = vectors
        else:
            self.vectors = np.concatenate([self.vectors, vectors])
        self.labels = np.concatenate([self.labels, np.array([product_id] * n, dtype="<U32")])
        self.sources = np.concatenate([self.sources, np.array([source] * n, dtype="<U128")])

    def remove(self, source: str) -> int:
        """Drop every vector that came from `source` ("pid/filename"). Returns how many were removed."""
        keep = self.sources != source
        removed = int((~keep).sum())
        self.vectors, self.labels, self.sources = self.vectors[keep], self.labels[keep], self.sources[keep]
        return removed

    @classmethod
    def build(cls, embedder, refs_dir: Path = config.REFS_DIR,
              cache: Path = config.GALLERY_CACHE, valid_ids: set[str] | None = None):
        """Load the gallery from cache if still valid, else embed all reference photos and re-cache.

        Each photo is trimmed of its plain border, augmented (see _augment) and embedded.
        Folders whose name is not in `valid_ids` (products missing from the catalog) are skipped.
        """
        fp = _refs_fingerprint(refs_dir) if refs_dir.exists() else "empty"
        if cache.exists():
            data = np.load(cache, allow_pickle=False)
            if (str(data["fingerprint"]) == fp and str(data["model"]) == config.EMBED_MODEL
                    and "preproc" in data and str(data["preproc"]) == PREPROC_VERSION):
                return cls(data["vectors"], data["labels"], data["sources"])

        images, labels, sources = [], [], []
        if refs_dir.exists():
            for pdir in sorted(d for d in refs_dir.iterdir() if d.is_dir()):
                if valid_ids is not None and pdir.name not in valid_ids:
                    print(f"[gallery] skipping refs/{pdir.name}: not in catalog")
                    continue
                for f in sorted(pdir.iterdir()):
                    if f.suffix.lower() not in IMG_EXT:
                        continue
                    with Image.open(f) as im:
                        im = trim_background(ImageOps.exif_transpose(im))
                        for aug in _augment(im):
                            images.append(aug)
                            labels.append(pdir.name)
                            sources.append(f"{pdir.name}/{f.name}")
        vectors = embedder.embed(images) if images else np.zeros((0, 1), np.float32)
        labels_arr = np.array(labels, dtype="<U32")
        sources_arr = np.array(sources, dtype="<U128")
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, vectors=vectors, labels=labels_arr, sources=sources_arr,
                 fingerprint=np.array(fp), model=np.array(config.EMBED_MODEL),
                 preproc=np.array(PREPROC_VERSION))
        return cls(vectors, labels_arr, sources_arr)
    def match(self, query: np.ndarray, top_k: int = config.TOP_K, exclude: set[str] | None = None):
        """For each query vector return [(product_id, similarity), ...] best-first, one per product.

        Products in `exclude` (e.g. hidden ones) are skipped, so they never get guessed.
        """
        if len(self.labels) == 0 or len(query) == 0:
            return [[] for _ in range(len(query))]
        exclude = exclude or set()
        sims = query @ self.vectors.T  # cosine, since both sides are normalised
        results = []
        for row in sims:
            best: dict[str, float] = {}
            for idx in np.argsort(-row):
                pid = str(self.labels[idx])
                if pid not in best and pid not in exclude:
                    best[pid] = float(row[idx])
                    if len(best) == top_k:
                        break
            results.append(sorted(best.items(), key=lambda kv: -kv[1]))
        return results
