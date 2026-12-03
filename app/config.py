"""Central settings: file locations, model names and recognition thresholds.

Values set with _env() can be overridden by an environment variable of the same name
(e.g. `$env:MATCH_THRESHOLD = "0.6"` before starting uvicorn) or by a line in the git-ignored
`.env` file in the project folder (real environment variables win over `.env`). Paths are fixed.
"""
import os
from pathlib import Path

from dotenv import load_dotenv   # comes with uvicorn[standard]

ROOT = Path(__file__).resolve().parent.parent   # project folder (contains app/, static/, data/)
load_dotenv(ROOT / ".env")                       # does not override variables already set
DATA_DIR = ROOT / "data"                         # everything the app reads/writes at runtime
CATALOG_CSV = DATA_DIR / "catalog.csv"           # products: id, name, price, category, hidden
RETIRED_IDS = DATA_DIR / "retired_ids.txt"  # ids of deleted products; never handed out again
PROMOS_FILE = DATA_DIR / "promotions.json"  # promotions managed on the staff page
REFS_DIR = DATA_DIR / "refs"            # refs/<product_id>/*.jpg  — reference photos per product
GALLERY_CACHE = DATA_DIR / "gallery.npz"  # cached embeddings, rebuilt when refs change
SCANS_DIR = DATA_DIR / "scans"           # the most recent uploaded photos (SCANS_KEEP of them) live here
PENDING_DIR = DATA_DIR / "pending"       # buyer corrections waiting for admin review
LOG_FILE = DATA_DIR / "logs" / "checkouts.jsonl"  # what the system guessed vs what the buyer ended with
MAX_PENDING = 2000                       # stop accepting buyer corrections past this (disk-spam guard)


def _env(name, default, cast=str):
    """Setting `name` from the environment if set, else `default`; converted with `cast`."""
    return cast(os.environ.get(name, default))


# How many recent scan photos to keep in data/scans/; older ones are deleted on each new scan.
# A buyer's correction is cropped from its scan photo when they confirm, so keep a few more
# than the number of people who may be checking out at the same time.
SCANS_KEEP = _env("SCANS_KEEP", 5, int)


# Zero-shot detector. owlv2 = more accurate, slower on CPU. owlvit-base-patch32 = fast.
DETECTOR_MODEL = _env("DETECTOR_MODEL", "google/owlv2-base-patch16-ensemble")
# Minimum detector confidence for a box. Lower = finds more items but also more junk boxes.
DETECT_THRESHOLD = _env("DETECT_THRESHOLD", 0.15, float)
# Overlap (IoU) above which two boxes are treated as the same item and merged.
NMS_IOU = _env("NMS_IOU", 0.4, float)
# Generic "what a product looks like" prompts. The detector only finds *where* items are;
# *which* product it is comes from the embedding match below.
DETECT_QUERIES = [
    "a snack bag", "a food package", "a plastic bottle", "a drink can", "a glass bottle",
    "a carton box", "a supplement bottle", "a banana", "a boiled egg", "a sandwich",
    "a rice ball", "a salad box", "a fruit cup",
]

# Embedding model for recognising which product a crop is.
EMBED_MODEL = _env("EMBED_MODEL", "facebook/dinov2-small")
# Below this similarity a box is treated as background (screen, cable, glass...) and dropped.
# Measured on real desk photos with dinov2-small: background ≤0.30, real items ≥0.37.
REJECT_THRESHOLD = _env("REJECT_THRESHOLD", 0.32, float)
# Below this cosine similarity the crop is marked "unsure" and the user picks it manually.
# Real photos of the right product score ~0.55–0.95; wrong guesses on real photos ~0.37–0.55.
MATCH_THRESHOLD = _env("MATCH_THRESHOLD", 0.5, float)
# If the runner-up is this close AND costs a different amount, ask the user instead of guessing.
MARGIN_THRESHOLD = _env("MARGIN_THRESHOLD", 0.08, float)
# How many candidate products are returned per box (shown in the "system thinks" group).
TOP_K = 3

# Uploaded photos are shrunk so the longest side is at most this many pixels (speed on CPU).
MAX_IMAGE_SIDE = 1280

# PIN for the staff page (/staff/: HR reference photos + admin review), sent as the
# X-Staff-Pin header. If unset, staff endpoints only work from this computer.
STAFF_PIN = _env("STAFF_PIN", "")
