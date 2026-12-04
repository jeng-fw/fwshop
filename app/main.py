"""FWSHOP checkout — the FastAPI web server (all HTTP endpoints live here).

Who calls what:
  * Buyer page (static/index.html, no login): /api/scan, /api/quote, /api/catalog,
    /api/refimg, /api/feedback, /api/log.
  * Staff page (static/staff/index.html): everything under /api/staff/* plus /api/rebuild.
    Guarded by `staff()` — the X-Staff-Pin header must match config.STAFF_PIN, or, when no PIN
    is configured, the request must come from this computer.

Shared state (`state` dict, filled once in `lifespan` at startup):
  catalog   {product_id: Product}  — from data/catalog.csv; replaced as a whole on every edit
  promos    [promotion dict]       — from data/promotions.json
  detector  OWLv2 wrapper          — "where are the items in the photo?"
  embedder  DINOv2 wrapper         — crop → vector
  gallery   Gallery                — vectors of all reference photos, for nearest-neighbour matching

Locks:
  infer_lock — the torch models and the gallery are not thread-safe; every detect/embed/
               gallery change happens inside it (FastAPI runs sync endpoints on a thread pool).
  file_lock  — serialises writes to the pending queue, the log, catalog.csv and promotions.json.

Sections (in file order):
  helpers · buyer endpoints · staff: HR reference photos · staff: product management ·
  staff: promotions · staff: admin review of buyer corrections · misc (rebuild, errors, static files)
"""
import hmac
import io
import json
import math
import re
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import config
from .catalog import CATEGORIES, Product, load_catalog, next_product_id, save_catalog
from .detector import Detector
from .embedder import Embedder
from . import promotions as promo
from .recognizer import IMG_EXT, Gallery, _augment, trim_background

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")          # product ids (today: 4-digit SKUs)
HEX12_RE = re.compile(r"^[0-9a-f]{12}$")               # scan ids and pending-review ids
REF_FILE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,96}$")    # reference photo file names (no path parts)
LOCAL_CLIENTS = {"127.0.0.1", "::1", "localhost"}

state: dict = {}
infer_lock = threading.Lock()  # torch models are not safe to share across concurrent requests
file_lock = threading.Lock()   # pending queue + log file

# Newest scan number seen per buyer page (client id -> seq). When a buyer takes a new photo
# before the previous one is processed, the old one is skipped instead of hogging the models.
CLIENT_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
MAX_CLIENTS = 1000                      # forget the oldest pages beyond this many
latest_scan: "OrderedDict[str, int]" = OrderedDict()
latest_lock = threading.Lock()


class Superseded(Exception):
    """Raised when a newer photo from the same buyer page arrived while this one waited."""


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: create data folders, load catalog + promotions, load both models, build the gallery.

    Loading the models takes ~30–40 s on CPU; the gallery comes from data/gallery.npz when the
    reference photos haven't changed, otherwise every photo is embedded again.
    """
    for d in (config.SCANS_DIR, config.REFS_DIR, config.PENDING_DIR, config.LOG_FILE.parent):
        d.mkdir(parents=True, exist_ok=True)
    state["catalog"] = load_catalog(config.CATALOG_CSV)
    state["promos"] = promo.load_promos(config.PROMOS_FILE)
    t = time.time()
    state["detector"] = Detector()
    state["embedder"] = Embedder()
    _rebuild_gallery()
    print(f"[startup] models ready in {time.time() - t:.1f}s; "
          f"{len(state['catalog'])} products, {len(state['gallery'].product_ids)} with reference photos")
    if not config.STAFF_PIN:
        print("[startup] STAFF_PIN not set: /staff/ works only from this computer")
    yield


app = FastAPI(title="FWSHOP checkout", lifespan=lifespan)


# --- helpers ----------------------------------------------------------------------------------

def _rebuild_gallery():
    """(Re)build the reference-photo gallery for every product in the catalog (hidden ones too)."""
    # Paths are passed explicitly: Gallery.build's own defaults are fixed at import time.
    state["gallery"] = Gallery.build(state["embedder"], refs_dir=config.REFS_DIR,
                                     cache=config.GALLERY_CACHE, valid_ids=set(state["catalog"]))


def staff(request: Request):
    """Gate for HR/admin endpoints: the PIN if one is configured, else this computer only.

    Used as `dependencies=[Depends(staff)]`. Raises 401 (wrong PIN) or 403 (remote, no PIN set).
    compare_digest avoids leaking the PIN through response timing.
    """
    if config.STAFF_PIN:
        given = request.headers.get("x-staff-pin", "")
        if not hmac.compare_digest(given.encode(), config.STAFF_PIN.encode()):
            raise HTTPException(401, "wrong PIN")
    elif request.client is None or request.client.host not in LOCAL_CLIENTS:
        raise HTTPException(403, "staff page: set STAFF_PIN to use it from other devices")


def _check_id(pid: str):
    """400 unless `pid` is a well-formed id of a product in the catalog (hidden ones count)."""
    if not ID_RE.match(pid) or pid not in state["catalog"]:
        raise HTTPException(400, f"unknown product id: {pid}")


async def _read_image(file: UploadFile) -> Image.Image:
    """Read an uploaded photo safely: size cap, real image check, EXIF rotation, RGB, downscale.

    Returns an RGB image whose longest side is at most config.MAX_IMAGE_SIDE.
    """
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "image too large (max 15 MB)")
    try:
        im = Image.open(io.BytesIO(data))
        im = ImageOps.exif_transpose(im).convert("RGB")  # phone photos are often rotated via EXIF
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "not a valid image")
    im.thumbnail((config.MAX_IMAGE_SIDE, config.MAX_IMAGE_SIDE))
    return im


def _crop(im: Image.Image, box, pad: float = 0.04) -> Image.Image:
    """Crop `box` [x0, y0, x1, y1] out of `im`, grown by `pad` (fraction of box size), clipped to the image."""
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    return im.crop((max(0, x0 - px), max(0, y0 - py), min(im.width, x1 + px), min(im.height, y1 + py)))


def _add_reference(product_id: str, crop: Image.Image, filename: str):
    """Save a crop as a reference photo and add it to the live gallery right away.

    Writes data/refs/<product_id>/<filename>. The gallery entry is tagged "<id>/<filename>" so
    the photo can be removed again later. data/gallery.npz is refreshed on the next startup.

    The file is saved as-is, but the vectors come from the border-trimmed photo, exactly like
    Gallery.build() does at startup, so matching doesn't change after a restart.
    """
    out_dir = config.REFS_DIR / product_id
    out_dir.mkdir(parents=True, exist_ok=True)
    crop.save(out_dir / filename, quality=92)
    with infer_lock:
        vecs = state["embedder"].embed(_augment(trim_background(crop)))
        state["gallery"].add(vecs, product_id, f"{product_id}/{filename}")


def _ref_files(pid: str):
    """All reference photo files of a product, sorted by name ([] if it has none)."""
    d = config.REFS_DIR / pid
    return sorted(f for f in d.glob("*") if f.suffix.lower() in IMG_EXT) if d.exists() else []


def decide(cands: list[dict]) -> str:
    """Classify one detection from its best-first candidates.

    background  — nothing in the gallery looks like it; not a product (dropped)
    unsure      — too weak, or top two too close and priced differently; user must pick
    price_safe  — top two too close but same price, so the bill is right either way
    confident   — accept the top candidate

    `cands` items need "similarity" and "price". Thresholds come from config (env-overridable).
    """
    if not cands or cands[0]["similarity"] < config.REJECT_THRESHOLD:
        return "background"
    best = cands[0]
    if best["similarity"] < config.MATCH_THRESHOLD:
        return "unsure"
    if len(cands) > 1 and best["similarity"] - cands[1]["similarity"] < config.MARGIN_THRESHOLD:
        return "price_safe" if cands[1]["price"] == best["price"] else "unsure"
    return "confident"


# --- buyer endpoints --------------------------------------------------------------------------

def _register_scan(client: str, seq: int):
    """Remember `seq` as the newest scan of this page (never lowers it if requests arrive out of order)."""
    with latest_lock:
        if seq > latest_scan.get(client, -1):
            latest_scan[client] = seq
        latest_scan.move_to_end(client)
        while len(latest_scan) > MAX_CLIENTS:
            latest_scan.popitem(last=False)


def _is_superseded(client: str | None, seq: int) -> bool:
    """True if the same page has sent a newer photo since this one."""
    if client is None:
        return False
    with latest_lock:
        return latest_scan.get(client, seq) > seq


def _run_models(im: Image.Image, client: str | None, seq: int):
    """Detect + embed + match one photo. Runs in a worker thread (keeps the server responsive).

    Waits for the models (one photo at a time); once it gets them, gives up if this photo
    has been replaced in the meantime. Returns (dets, matches, detect_s, recognize_s).
    """
    with infer_lock:
        if _is_superseded(client, seq):
            raise Superseded
        t0 = time.time()
        dets = state["detector"].detect(im)
        t1 = time.time()
        crops = [_crop(im, d["box"]) for d in dets]
        vecs = state["embedder"].embed(crops)
        hidden = {pid for pid, p in state["catalog"].items() if p.hidden}
        matches = state["gallery"].match(vecs, exclude=hidden)
        t2 = time.time()
    return dets, matches, t1 - t0, t2 - t1


def _prune_scans():
    """Delete all but the newest config.SCANS_KEEP photos in data/scans/ (by modified time)."""
    files = sorted(config.SCANS_DIR.glob("*.jpg"), key=lambda f: f.stat().st_mtime, reverse=True)
    for f in files[config.SCANS_KEEP:]:
        f.unlink(missing_ok=True)


@app.post("/api/scan")
async def scan(request: Request, file: UploadFile = File(...),
               client_id: str = Form(""), seq: int = Form(0)):
    """Buyer page: photo of the picked items → list of detected items with guesses.

    Pipeline: save photo to data/scans/<scan_id>.jpg → detect boxes → crop + embed each box →
    nearest products in the gallery (hidden products excluded) → `decide()` per box.

    Returns {scan_id, width, height, items, rejected_background, timing, gallery_size}.
    Each item: {box, score, product_id (None = ask the buyer), candidates (top 3 with
    similarity), price_safe_if_wrong}. Boxes judged "background" are left out (counted only).
    Prices with promotions are NOT computed here — the page calls /api/quote for that.

    `client_id` + `seq` (optional, sent by the buyer page) let the server skip a photo that the
    same page has already replaced with a newer one → 409 "superseded" (the page ignores it).
    """
    client = client_id if CLIENT_RE.match(client_id) else None
    if client:
        _register_scan(client, seq)
    im = await _read_image(file)
    scan_id = uuid.uuid4().hex[:12]
    im.save(config.SCANS_DIR / f"{scan_id}.jpg", quality=90)   # saved even if the scan is skipped below
    _prune_scans()

    if await request.is_disconnected():        # buyer cancelled before we started
        raise HTTPException(409, "superseded")
    try:
        dets, matches, detect_s, recognize_s = await run_in_threadpool(_run_models, im, client, seq)
    except Superseded:
        raise HTTPException(409, "superseded")

    catalog = state["catalog"]
    have_gallery = len(state["gallery"].labels) > 0
    items, rejected = [], 0
    for d, cands in zip(dets, matches):
        cand_list = [{**catalog[pid].to_dict(), "similarity": round(sim, 3)}
                     for pid, sim in cands if pid in catalog]
        decision = decide(cand_list)
        # With an empty gallery every box looks like "background"; keep them so the buyer can pick.
        if decision == "background" and have_gallery:
            rejected += 1
            continue
        best = cand_list[0] if decision in ("confident", "price_safe") else None
        items.append({**d, "product_id": best["id"] if best else None, "candidates": cand_list,
                      "price_safe_if_wrong": decision == "price_safe"})
    items.sort(key=lambda it: (it["box"][1] // 200, it["box"][0]))  # rough reading order

    return {"scan_id": scan_id, "width": im.width, "height": im.height, "items": items,
            "rejected_background": rejected,
            "timing": {"detect_s": round(detect_s, 2), "recognize_s": round(recognize_s, 2)},
            "gallery_size": len(state["gallery"].product_ids)}


@app.post("/api/feedback")
async def feedback(scan_id: str = Form(...), product_id: str = Form(...),
                   predicted: str = Form(""),
                   x0: float = Form(...), y0: float = Form(...),
                   x1: float = Form(...), y1: float = Form(...)):
    """A buyer corrected an item. Queue the crop for admin review; it is NOT used until approved.

    Buyers may pick wrongly (or pick something cheaper), so their labels never go straight
    into the reference gallery.

    Called by the buyer page on confirm, once per box the buyer changed. Writes
    data/pending/<id>.jpg (the crop) + <id>.json (scan, box, proposed and predicted product).
    Returns {ok, queued: <id>}; 503 when the queue already holds config.MAX_PENDING items.
    """
    _check_id(product_id)
    if predicted and predicted not in state["catalog"]:
        predicted = ""
    if not HEX12_RE.match(scan_id):
        raise HTTPException(400, "bad scan id")
    path = config.SCANS_DIR / f"{scan_id}.jpg"
    if not path.exists():
        raise HTTPException(404, "scan not found")
    with Image.open(path) as im:
        crop = _crop(im.convert("RGB"), (x0, y0, x1, y1), pad=0)
    if crop.width < 16 or crop.height < 16:
        raise HTTPException(400, "box too small")
    with file_lock:
        if sum(1 for _ in config.PENDING_DIR.glob("*.json")) >= config.MAX_PENDING:
            raise HTTPException(503, "review queue full")
        pid = uuid.uuid4().hex[:12]
        crop.save(config.PENDING_DIR / f"{pid}.jpg", quality=92)
        meta = {"id": pid, "scan_id": scan_id, "box": [x0, y0, x1, y1], "proposed": product_id,
                "predicted": predicted or None, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (config.PENDING_DIR / f"{pid}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return {"ok": True, "queued": pid}


class LogItem(BaseModel):
    """One detected box in a checkout log entry: the system's guess vs the buyer's final choice."""
    box: list[float] | None = Field(default=None, max_length=4)
    predicted: str | None = None      # what the system said (None = it asked the buyer)
    final: str | None = None          # what the buyer ended with (None = deleted the box)
    qty: int = Field(default=1, ge=1, le=99)  # pieces in this box (several identical items, one box)


class CheckoutLog(BaseModel):
    """Body of POST /api/log — one line of data/logs/checkouts.jsonl."""
    scan_id: str | None = None
    detected: list[LogItem] = Field(default_factory=list, max_length=100)
    added: list[str] = Field(default_factory=list, max_length=100)  # items the detector missed
    total: float | None = None        # amount shown to the buyer (after promotions)
    discount: float | None = None     # how much promotions took off
    promos: list[str] = Field(default_factory=list, max_length=50)  # promotion ids used


@app.post("/api/log")
def log_checkout(entry: CheckoutLog):
    """Record what the system guessed vs what the buyer ended with — the raw data for accuracy reports.

    Called by the buyer page on confirm (fire-and-forget). Validates ids, then appends one JSON
    line (plus a timestamp) to data/logs/checkouts.jsonl. Read by tools/accuracy_report.py.
    """
    cat = state["catalog"]
    if entry.scan_id is not None and not HEX12_RE.match(entry.scan_id):
        raise HTTPException(400, "bad scan id")
    for it in entry.detected:
        for v in (it.predicted, it.final):
            if v is not None and v not in cat:
                raise HTTPException(400, f"unknown product id: {v}")
    if any(a not in cat for a in entry.added):
        raise HTTPException(400, "unknown product id in added")
    line = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **entry.model_dump()}
    with file_lock, open(config.LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    return {"ok": True}


@app.get("/api/catalog")
def get_catalog():
    """Products buyers can see (hidden ones left out), with any promotion running right now.

    Each item: Product fields + has_refs, real_photos (see `_product_info`) + offer
    (None, or {discount?, deals} from promotions.product_offer).
    """
    now, promos = datetime.now(), state.get("promos", [])
    return [{**_product_info(p), "offer": promo.product_offer(p, promos, now)}
            for p in state["catalog"].values() if not p.hidden]


class QuoteItem(BaseModel):
    """One row of the buyer's list. `key` is the page's row id, echoed back so it can match lines."""
    key: int
    id: str
    qty: int = Field(default=1, ge=1, le=99)


class QuoteIn(BaseModel):
    """Body of POST /api/quote."""
    items: list[QuoteItem] = Field(default_factory=list, max_length=200)


@app.post("/api/quote")
def get_quote(body: QuoteIn):
    """Price the buyer's list with today's promotions. Pure arithmetic — no models, instant.

    Called by the buyer page whenever its list changes. Returns promotions.quote(): per-row
    lines (base_total, discount, total, percent, promos) and subtotal / discount / total.
    Unknown product ids are skipped.
    """
    items = [(it.key, it.id, it.qty) for it in body.items]
    return promo.quote(items, state["catalog"], state.get("promos", []), datetime.now())


def _product_info(p: Product) -> dict:
    """Product fields + has_refs (any photo in the gallery) + real_photos (office photos count)."""
    # "real" photos = taken in the office (HR or approved corrections), not the website picture
    real = sum(1 for f in _ref_files(p.id) if not f.stem.startswith("site"))
    return {**p.to_dict(), "has_refs": p.id in state["gallery"].product_ids, "real_photos": real}


@app.get("/api/refimg/{pid}")
def ref_image(pid: str):
    """Public thumbnail of a product (buyer page, price list, popup, staff lists).

    Serves the photo staff picked for the product (Product.thumb) if it still exists; otherwise
    the website photo (site.*) when there is one, else the first office photo.
    """
    _check_id(pid)
    files = _ref_files(pid)
    chosen = state["catalog"][pid].thumb
    f = next((x for x in files if chosen and x.name == chosen), None)
    if f is None:
        # Automatic: prefer the clean catalog photo.
        files.sort(key=lambda x: (not x.stem.startswith("site"), x.name))
        if not files:
            raise HTTPException(404, "no reference image")
        f = files[0]
    return Response(_thumb_jpeg(str(f), f.stat().st_mtime_ns), media_type="image/jpeg")


@lru_cache(maxsize=512)
def _thumb_jpeg(path: str, mtime_ns: int) -> bytes:
    """Catalog photo with its plain white margin trimmed, shrunk to 480 px (cached per file version).

    Catalog photos have very different amounts of white border, so untrimmed they make products
    look different sizes in the card grids. `mtime_ns` is only part of the cache key.
    """
    with Image.open(path) as im:
        im = trim_background(ImageOps.exif_transpose(im).convert("RGB"))
    im.thumbnail((480, 480))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return buf.getvalue()


# --- staff: HR reference photos ---------------------------------------------------------------

@app.get("/api/staff/check", dependencies=[Depends(staff)])
def staff_check():
    """Staff page login check: 200 if the PIN (or local access) is accepted."""
    return {"ok": True}


def _detect_closeup(im: Image.Image):
    """Detector call for a close-up of one product (allows a box that fills the frame)."""
    with infer_lock:
        return state["detector"].detect(im, max_area=0.95)


def _box_area(d: dict) -> float:
    """Area of a detection {"box": [x0, y0, x1, y1], ...}."""
    b = d["box"]
    return (b[2] - b[0]) * (b[3] - b[1])


@app.post("/api/staff/ref/preview", dependencies=[Depends(staff)])
async def staff_ref_preview(file: UploadFile = File(...)):
    """Step 1 of an HR photo: show where the product seems to be. Nothing is saved or learned.

    Returns {width, height, boxes: [{box, score}]} — boxes biggest first, in the pixel space of the
    returned width/height (the photo after the same downscale /api/staff/ref applies). The staff
    page draws them on the photo; HR picks one (or retakes) and sends the same photo to /api/staff/ref.
    """
    im = await _read_image(file)
    dets = await run_in_threadpool(_detect_closeup, im)
    return {"width": im.width, "height": im.height, "boxes": sorted(dets, key=_box_area, reverse=True)}


@app.post("/api/staff/ref", dependencies=[Depends(staff)])
async def staff_add_ref(product_id: str = Form(...), file: UploadFile = File(...),
                        x0: float | None = Form(None), y0: float | None = Form(None),
                        x1: float | None = Form(None), y1: float | None = Form(None)):
    """Step 2 of an HR photo: crop the product HR confirmed and keep it as a reference.

    Staff page, "ถ่ายรูป" tab. Saves data/refs/<id>/hr_<time>_<rand>.jpg and adds it to the
    live gallery (usable for matching immediately).

    x0..y1 = the box HR picked in the /api/staff/ref/preview coordinates (all four, or none).
    Without a box the biggest detected one is used; if nothing is detected the photo is refused
    (422) — a whole uncropped photo with background would hurt matching.
    Returns {ok, file, box, auto_cropped (True when no box was given)}.
    """
    _check_id(product_id)
    im = await _read_image(file)
    given = [x0, y0, x1, y1]
    if any(v is not None for v in given):
        if any(v is None or not math.isfinite(v) for v in given):
            raise HTTPException(400, "box needs x0, y0, x1 and y1")
        box = [min(max(x0, 0), im.width), min(max(y0, 0), im.height),
               min(max(x1, 0), im.width), min(max(y1, 0), im.height)]
        if box[2] - box[0] < 16 or box[3] - box[1] < 16:
            raise HTTPException(400, "box too small")
    else:
        dets = await run_in_threadpool(_detect_closeup, im)  # close-ups: the product may fill the frame
        if not dets:
            raise HTTPException(422, "ไม่พบตัวสินค้าในรูป — ถ่ายใหม่ให้เห็นสินค้าชัดขึ้น")
        box = max(dets, key=_box_area)["box"]  # one product per photo: smaller boxes are labels/parts
    name = f"hr_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
    await run_in_threadpool(_add_reference, product_id, _crop(im, box), name)
    return {"ok": True, "file": name, "box": box, "auto_cropped": not any(v is not None for v in given)}


@app.get("/api/staff/refs/{pid}", dependencies=[Depends(staff)])
def staff_list_refs(pid: str):
    """List a product's reference photos: [{file, kind}], kind = site (website) | hr | buyer (approved correction)."""
    _check_id(pid)
    return [{"file": f.name, "kind": "site" if f.stem.startswith("site") else
             ("hr" if f.name.startswith("hr_") else "buyer")} for f in _ref_files(pid)]


def _ref_path(pid: str, fname: str):
    """Resolve data/refs/<pid>/<fname> safely (no path traversal); 400/404 otherwise."""
    _check_id(pid)
    if not REF_FILE_RE.match(fname) or ".." in fname:
        raise HTTPException(400, "bad file name")
    path = config.REFS_DIR / pid / fname
    if not path.is_file():
        raise HTTPException(404, "not found")
    return path


@app.get("/api/staff/refimg/{pid}/{fname}", dependencies=[Depends(staff)])
def staff_ref_image(pid: str, fname: str):
    """One specific reference photo (staff page photo grid; fetched with the PIN header)."""
    return FileResponse(_ref_path(pid, fname))


@app.delete("/api/staff/ref/{pid}/{fname}", dependencies=[Depends(staff)])
def staff_delete_ref(pid: str, fname: str):
    """Delete a reference photo: removes the file and its vectors from the live gallery.

    Returns {ok, vectors_removed} (one photo = several augmented vectors).
    """
    path = _ref_path(pid, fname)
    path.unlink()
    with infer_lock:
        removed = state["gallery"].remove(f"{pid}/{fname}")
    return {"ok": True, "vectors_removed": removed}


# --- staff: product management -----------------------------------------------------------------

class ProductIn(BaseModel):
    """Body for creating a product (the id is assigned by the server)."""
    name: str = Field(min_length=1, max_length=120)
    price: float = Field(gt=0, lt=100000)
    category: str


class ProductPatch(BaseModel):
    """Body for editing a product: only the fields that are sent get changed."""
    name: str | None = Field(default=None, min_length=1, max_length=120)
    price: float | None = Field(default=None, gt=0, lt=100000)
    category: str | None = None
    hidden: bool | None = None
    thumb: str | None = Field(default=None, max_length=96)   # reference photo file; "" = back to automatic


def _retired_ids() -> set[str]:
    """Ids of deleted products (data/retired_ids.txt) — never handed out again."""
    p = config.RETIRED_IDS
    return set(p.read_text(encoding="utf-8").split()) if p.exists() else set()


def _check_category(cat: str | None):
    """400 unless `cat` is None or one of catalog.CATEGORIES."""
    if cat is not None and cat not in CATEGORIES:
        raise HTTPException(400, f"category must be one of {list(CATEGORIES)}")


def _save_products(products: dict[str, Product]):
    """Write catalog.csv and make `products` the live catalog. Call inside file_lock."""
    save_catalog(config.CATALOG_CSV, products)
    state["catalog"] = products   # swap in a new dict; readers never see a half-updated one


def _usage(pid: str) -> list[str]:
    """Why a product can't be deleted (empty list = never used, safe to delete).

    Checks: office photos, pending review items, any mention in the checkout log.
    The reasons are Thai because the staff page shows them as-is.
    """
    reasons = []
    real = sum(1 for f in _ref_files(pid) if not f.stem.startswith("site"))
    if real:
        reasons.append(f"มีรูปจริง {real} รูป")
    if any(json.loads(m.read_text(encoding="utf-8")).get("proposed") == pid
           for m in config.PENDING_DIR.glob("*.json")):
        reasons.append("มีรายการรอตรวจ")
    if config.LOG_FILE.exists():
        needle = f'"{pid}"'   # ids appear quoted in the JSON lines
        with open(config.LOG_FILE, encoding="utf-8") as f:
            if any(needle in line for line in f):
                reasons.append("มีประวัติการใช้งานใน log")
    return reasons


@app.get("/api/staff/products", dependencies=[Depends(staff)])
def staff_products():
    """All products including hidden ones, with whether each one can still be deleted.

    Staff page product lists. Each item: `_product_info` + delete_blocked (list of reasons).
    """
    return [{**_product_info(p), "delete_blocked": _usage(p.id)} for p in state["catalog"].values()]


@app.post("/api/staff/products", dependencies=[Depends(staff)])
def staff_create_product(body: ProductIn):
    """Create a product with the next free 4-digit SKU; saves catalog.csv. Returns the new product info."""
    _check_category(body.category)
    name = body.name.strip()
    if not name:
        raise HTTPException(400, "name is empty")
    with file_lock:
        products = dict(state["catalog"])
        pid = next_product_id(set(products), _retired_ids())
        products[pid] = Product(pid, name, body.price, body.category)
        _save_products(products)
    return _product_info(products[pid])


@app.patch("/api/staff/products/{pid}", dependencies=[Depends(staff)])
def staff_update_product(pid: str, body: ProductPatch):
    """Edit name / price / category / thumbnail, or hide / unhide a product. The id never changes.

    Hidden products disappear from the buyer page and are never guessed by /api/scan,
    but keep their photos and history. `thumb` must name one of the product's reference
    photos (400 otherwise); "" clears the choice.
    """
    _check_id(pid)
    _check_category(body.category)
    changes = body.model_dump(exclude_none=True)
    if changes.get("thumb") and changes["thumb"] not in {f.name for f in _ref_files(pid)}:
        raise HTTPException(400, "no such photo for this product")
    if "name" in changes:
        changes["name"] = changes["name"].strip()
        if not changes["name"]:
            raise HTTPException(400, "name is empty")
    with file_lock:
        products = dict(state["catalog"])
        products[pid] = Product(**{**products[pid].to_dict(), **changes})
        _save_products(products)
    return _product_info(products[pid])


@app.put("/api/staff/products/{pid}/site-photo", dependencies=[Depends(staff)])
async def staff_set_site_photo(pid: str, file: UploadFile = File(...)):
    """Upload a product's catalog-style picture (like the website photo) and make it the thumbnail.

    Saved as data/refs/<pid>/site.jpg, replacing any earlier site.* photo (and its gallery vectors),
    and added to the live gallery like every reference photo. The file is used as-is (no auto-crop),
    so it should be a clean single-product picture. Returns the product info.
    """
    _check_id(pid)
    im = await _read_image(file)

    def replace_site_photo():
        for f in _ref_files(pid):
            if f.stem.startswith("site"):
                f.unlink()
                with infer_lock:
                    state["gallery"].remove(f"{pid}/{f.name}")
        _add_reference(pid, im, "site.jpg")

    await run_in_threadpool(replace_site_photo)
    with file_lock:
        products = dict(state["catalog"])
        products[pid] = Product(**{**products[pid].to_dict(), "thumb": "site.jpg"})
        _save_products(products)
    return _product_info(products[pid])


@app.delete("/api/staff/products/{pid}", dependencies=[Depends(staff)])
def staff_delete_product(pid: str):
    """Hard delete — only for a product that was never used (e.g. created with a typo).

    Anything with photos or history should be hidden instead.

    409 with the reasons if it was used. Otherwise: removes it from catalog.csv, retires the id,
    deletes its reference photos (normally just the website one) and their gallery vectors.
    """
    _check_id(pid)
    with file_lock:
        reasons = _usage(pid)
        if reasons:
            raise HTTPException(409, "ลบไม่ได้: " + ", ".join(reasons) + " — ใช้ซ่อนแทน")
        products = dict(state["catalog"])
        del products[pid]
        _save_products(products)
        with open(config.RETIRED_IDS, "a", encoding="utf-8") as f:
            f.write(pid + "\n")
        ref_dir = config.REFS_DIR / pid
        for f in _ref_files(pid):
            f.unlink()
        if ref_dir.exists() and not any(ref_dir.iterdir()):
            ref_dir.rmdir()
    with infer_lock:
        for f in [s for s in set(state["gallery"].sources.tolist()) if s.startswith(f"{pid}/")]:
            state["gallery"].remove(f)
    return {"ok": True}


# --- staff: promotions -------------------------------------------------------------------------
# The pricing rules themselves live in app/promotions.py; this section only validates, stores
# (data/promotions.json) and decorates promotions for the staff page.

HHMM_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


class PromoIn(BaseModel):
    """Body for creating / replacing a promotion (see app/promotions.py for what each field means).

    kind "discount" uses discount_type ("amount" | "percent") + value;
    kind "buy_get" uses buy + get. Targets: products and/or categories.
    Schedule fields are all optional: start/end ("YYYY-MM-DDTHH:MM"), days (0=Mon … 6=Sun),
    time_from/time_to ("HH:MM", both or neither).
    """
    name: str = Field(min_length=1, max_length=80)
    kind: str
    discount_type: str | None = None
    value: float | None = Field(default=None, gt=0, lt=100000)
    buy: int | None = Field(default=None, ge=1, le=20)
    get: int | None = Field(default=None, ge=1, le=20)
    products: list[str] = Field(default_factory=list, max_length=1000)
    categories: list[str] = Field(default_factory=list, max_length=10)
    start: str | None = None
    end: str | None = None
    days: list[int] = Field(default_factory=list, max_length=7)
    time_from: str | None = None
    time_to: str | None = None
    enabled: bool = True


def _clean_promo(body: PromoIn) -> dict:
    """Validate a PromoIn and normalise it into the dict that is stored.

    Clears fields that don't belong to the chosen kind, dedupes/sorts targets, normalises
    datetimes to "YYYY-MM-DDTHH:MM". Raises 400 with a Thai message the staff page shows as-is.
    """
    d = body.model_dump()
    d["name"] = d["name"].strip()
    if not d["name"]:
        raise HTTPException(400, "ใส่ชื่อโปรโมชั่น")
    if d["kind"] not in promo.KINDS:
        raise HTTPException(400, "ประเภทโปรไม่ถูกต้อง")
    if d["kind"] == "discount":
        if d["discount_type"] not in promo.DISCOUNT_TYPES or not d["value"]:
            raise HTTPException(400, "ใส่ส่วนลดเป็นบาทหรือ %")
        if d["discount_type"] == "percent" and d["value"] > 100:
            raise HTTPException(400, "ส่วนลดเกิน 100%")
        d["buy"] = d["get"] = None
    else:
        if not d["buy"] or not d["get"]:
            raise HTTPException(400, "ใส่จำนวนซื้อและจำนวนแถม")
        d["discount_type"] = d["value"] = None
    d["products"] = sorted(set(d["products"]))
    d["categories"] = sorted(set(d["categories"]))
    unknown = [x for x in d["products"] if x not in state["catalog"]]
    if unknown or any(c not in CATEGORIES for c in d["categories"]):
        raise HTTPException(400, "มีสินค้าหรือหมวดที่ไม่รู้จัก")
    if not d["products"] and not d["categories"]:
        raise HTTPException(400, "เลือกสินค้าหรือหมวดอย่างน้อย 1 อย่าง")
    for k in ("start", "end"):
        if d[k]:
            try:
                d[k] = datetime.fromisoformat(d[k]).strftime("%Y-%m-%dT%H:%M")
            except ValueError:
                raise HTTPException(400, "รูปแบบวันเวลาไม่ถูกต้อง")
    # Same fixed format on both sides, so plain string comparison orders them correctly.
    if d["start"] and d["end"] and d["end"] <= d["start"]:
        raise HTTPException(400, "วันสิ้นสุดต้องหลังวันเริ่ม")
    d["days"] = sorted({x for x in d["days"] if 0 <= x <= 6})
    if bool(d["time_from"]) != bool(d["time_to"]):
        raise HTTPException(400, "ใส่เวลาเริ่มและเวลาจบให้ครบ หรือเว้นว่างทั้งคู่")
    if d["time_from"] and not (HHMM_RE.match(d["time_from"]) and HHMM_RE.match(d["time_to"])):
        raise HTTPException(400, "รูปแบบเวลาไม่ถูกต้อง")
    return d


def _promo_products(p: dict) -> set[str]:
    """Ids of every catalog product a promotion covers (picked products + whole categories)."""
    return {pid for pid, prod in state["catalog"].items() if promo.applies_to(p, prod)}


def _overlaps(p: dict, others: list[dict]) -> list[str]:
    """Other live promotions that share a product and whose date ranges overlap with p.

    Only start/end dates are compared (weekday / daily windows are ignored), so this may warn
    about promotions that never actually run at the same moment. Returns their names.
    """
    mine = _promo_products(p)
    out = []
    for o in others:
        if o["id"] == p["id"] or not o.get("enabled", True):
            continue
        if (p.get("end") and o.get("start") and p["end"] <= o["start"]) or \
           (o.get("end") and p.get("start") and o["end"] <= p["start"]):
            continue
        if mine & _promo_products(o):
            out.append(o["name"])
    return out


def _promo_view(p: dict, now: datetime) -> dict:
    """A stored promotion + what the staff page shows: label, status, product_count, overlaps."""
    promos = state["promos"]
    return {**p, "label": promo.label(p), "status": promo.status(p, now),
            "product_count": len(_promo_products(p)), "overlaps": _overlaps(p, promos)}


def _save_promos(promos: list[dict]):
    """Write data/promotions.json and make `promos` live. Call inside file_lock."""
    promo.save_promos(config.PROMOS_FILE, promos)
    state["promos"] = promos


@app.get("/api/staff/promos", dependencies=[Depends(staff)])
def staff_promos():
    """All promotions (any status) for the staff "โปร" tab, each via `_promo_view`."""
    now = datetime.now()
    return [_promo_view(p, now) for p in state["promos"]]


@app.post("/api/staff/promos", dependencies=[Depends(staff)])
def staff_create_promo(body: PromoIn):
    """Create a promotion (id "pr" + 8 hex chars). Takes effect immediately if it is active now."""
    d = _clean_promo(body)
    d["id"] = "pr" + uuid.uuid4().hex[:8]
    d["created"] = datetime.now().strftime("%Y-%m-%dT%H:%M")
    with file_lock:
        _save_promos([*state["promos"], d])
    return _promo_view(d, datetime.now())


@app.put("/api/staff/promos/{prid}", dependencies=[Depends(staff)])
def staff_update_promo(prid: str, body: PromoIn):
    """Replace a promotion's settings (id and created time are kept). 404 if it doesn't exist."""
    d = _clean_promo(body)
    with file_lock:
        promos = list(state["promos"])
        idx = next((i for i, p in enumerate(promos) if p["id"] == prid), None)
        if idx is None:
            raise HTTPException(404, "not found")
        promos[idx] = {**promos[idx], **d}
        _save_promos(promos)
    return _promo_view(promos[idx], datetime.now())


@app.delete("/api/staff/promos/{prid}", dependencies=[Depends(staff)])
def staff_delete_promo(prid: str):
    """Delete a promotion. Past checkout logs keep its id. 404 if it doesn't exist."""
    with file_lock:
        promos = [p for p in state["promos"] if p["id"] != prid]
        if len(promos) == len(state["promos"]):
            raise HTTPException(404, "not found")
        _save_promos(promos)
    return {"ok": True}


# --- staff: admin review of buyer corrections -------------------------------------------------

def _pending_meta(pid: str) -> dict:
    """Load data/pending/<pid>.json (400 bad id, 404 missing)."""
    if not HEX12_RE.match(pid):
        raise HTTPException(400, "bad id")
    p = config.PENDING_DIR / f"{pid}.json"
    if not p.exists():
        raise HTTPException(404, "not found")
    return json.loads(p.read_text(encoding="utf-8"))


def _drop_pending(pid: str):
    """Remove a pending item's .json and .jpg (whichever exist)."""
    for ext in (".json", ".jpg"):
        (config.PENDING_DIR / f"{pid}{ext}").unlink(missing_ok=True)


@app.get("/api/staff/pending", dependencies=[Depends(staff)])
def staff_pending():
    """All buyer corrections waiting for review, oldest first (staff "ตรวจ" tab)."""
    items = [json.loads(p.read_text(encoding="utf-8")) for p in config.PENDING_DIR.glob("*.json")]
    return sorted(items, key=lambda m: m["time"])


@app.get("/api/staff/pending/{pid}/image", dependencies=[Depends(staff)])
def staff_pending_image(pid: str):
    """The crop of one pending correction."""
    _pending_meta(pid)
    return FileResponse(config.PENDING_DIR / f"{pid}.jpg")


@app.post("/api/staff/pending/{pid}/approve", dependencies=[Depends(staff)])
def staff_approve(pid: str, product_id: str = Form(...)):
    """Accept a buyer correction (optionally with a different product) as a reference photo.

    Saves the crop as data/refs/<product_id>/fb_<scan_id>_<pid>.jpg, adds it to the live
    gallery, and removes it from the queue.
    """
    _check_id(product_id)
    meta = _pending_meta(pid)
    with Image.open(config.PENDING_DIR / f"{pid}.jpg") as im:
        crop = im.convert("RGB")
    _add_reference(product_id, crop, f"fb_{meta['scan_id']}_{pid}.jpg")
    with file_lock:
        _drop_pending(pid)
    return {"ok": True}


@app.post("/api/staff/pending/{pid}/reject", dependencies=[Depends(staff)])
def staff_reject(pid: str):
    """Discard a buyer correction (deletes it from the queue; nothing is learned)."""
    _pending_meta(pid)
    with file_lock:
        _drop_pending(pid)
    return {"ok": True}


# --- misc ---------------------------------------------------------------------------------------

@app.post("/api/rebuild", dependencies=[Depends(staff)])
def rebuild():
    """Rebuild the gallery from data/refs (e.g. after copying photos in by hand). Staff only."""
    with infer_lock:
        _rebuild_gallery()
    return {"products_with_refs": len(state["gallery"].product_ids)}


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    """Log unexpected errors on the server and return a generic 500 (no internals leak to the client)."""
    print(f"[error] {request.url.path}: {exc!r}")
    return JSONResponse({"detail": "internal error"}, status_code=500)


# Everything that isn't /api/* is a static file: / → static/index.html, /staff/ → static/staff/index.html.
# Must stay last: a mount at "/" would otherwise swallow the API routes registered after it.
app.mount("/", StaticFiles(directory=config.ROOT / "static", html=True), name="static")
