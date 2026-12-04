"""HTTP-level tests of app/main.py endpoints: scan, feedback/review, log, staff product,
reference-photo and promotion management.

Models are replaced with fakes (no downloads) and the lifespan isn't run; state is set up by hand.
"""
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import config, main
from app.catalog import Product
from app.recognizer import Gallery


class FakeDetector:
    """Stand-in for the OWL detector: always returns one big box and one small box."""
    def detect(self, image, threshold=None, max_area=0.6):
        """Return two fixed boxes relative to the image size (same signature as Detector.detect)."""
        w, h = image.size
        return [{"box": [w * 0.1, h * 0.1, w * 0.6, h * 0.9], "score": 0.9},
                {"box": [w * 0.2, h * 0.2, w * 0.3, h * 0.3], "score": 0.5}]


class FakeEmbedder:
    """Stand-in for DINOv2: every image maps to the same unit vector [1, 0]."""
    def embed(self, images, batch_size=16):
        """Return one identical vector per image."""
        return np.tile(np.array([[1.0, 0.0]], np.float32), (len(images), 1))


def _jpeg(color=(200, 50, 50), size=(400, 300)):
    """Helper: bytes of a plain-colour JPEG to upload."""
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    """TestClient with every data path redirected to a temp folder and fake models in state.

    The app lifespan is not run, so nothing is downloaded. Staff PIN is "1234".
    """
    for name in ("REFS_DIR", "SCANS_DIR", "PENDING_DIR"):
        d = tmp_path / name.lower()
        d.mkdir()
        monkeypatch.setattr(config, name, d)
    monkeypatch.setattr(config, "GALLERY_CACHE", tmp_path / "gallery.npz")   # never touch the real cache
    monkeypatch.setattr(config, "LOG_FILE", tmp_path / "logs" / "c.jsonl")
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr(config, "STAFF_PIN", "1234")
    monkeypatch.setattr(config, "CATALOG_CSV", tmp_path / "catalog.csv")
    monkeypatch.setattr(config, "RETIRED_IDS", tmp_path / "retired.txt")
    monkeypatch.setattr(config, "PROMOS_FILE", tmp_path / "promotions.json")
    main.state.clear()
    main.state.update(
        catalog={"a01": Product("a01", "Apple", 10, "snack"), "b01": Product("b01", "Banana", 20, "snack")},
        detector=FakeDetector(), embedder=FakeEmbedder(),
        gallery=Gallery(np.zeros((0, 2), np.float32), np.array([], dtype="<U32")),
        promos=[],
    )
    return TestClient(main.app)


PIN = {"X-Staff-Pin": "1234"}


def test_staff_endpoints_need_pin(client):
    """Staff endpoints reject a missing or wrong PIN and accept the right one."""
    assert client.get("/api/staff/check").status_code == 401
    assert client.get("/api/staff/check", headers={"X-Staff-Pin": "nope"}).status_code == 401
    assert client.get("/api/staff/check", headers=PIN).status_code == 200
    assert client.post("/api/rebuild").status_code == 401


def test_hr_photo_is_cropped_saved_listed_and_deletable(client):
    """An HR photo is auto-cropped, saved, used at once, listed, and fully removed on delete."""
    r = client.post("/api/staff/ref", headers=PIN, data={"product_id": "a01"},
                    files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 200 and r.json()["auto_cropped"]
    fname = r.json()["file"]
    saved = config.REFS_DIR / "a01" / fname
    with Image.open(saved) as im:   # biggest box (50% x 80% + padding), not the whole photo
        assert im.width < 400 * 0.6 and im.height < 300 * 0.95
    g = main.state["gallery"]
    assert len(g.labels) > 0 and set(g.labels) == {"a01"}

    assert client.get("/api/catalog").json()[0]["real_photos"] == 1
    assert [f["kind"] for f in client.get("/api/staff/refs/a01", headers=PIN).json()] == ["hr"]

    assert client.delete(f"/api/staff/ref/a01/{fname}", headers=PIN).status_code == 200
    assert not saved.exists() and len(main.state["gallery"].labels) == 0


def _thumb_pixel(client, pid):
    """Colour of the top-left pixel of the product's public thumbnail."""
    r = client.get(f"/api/refimg/{pid}")
    assert r.status_code == 200
    return Image.open(io.BytesIO(r.content)).getpixel((5, 5))


def test_staff_can_pick_the_thumbnail(client):
    """The chosen photo becomes the thumbnail, survives a reload, resets to automatic, and rejects strangers."""
    d = config.REFS_DIR / "a01"
    d.mkdir()
    Image.new("RGB", (80, 80), (255, 0, 0)).save(d / "hr_a.jpg")    # automatic pick (first by name)
    Image.new("RGB", (80, 80), (0, 0, 255)).save(d / "hr_b.jpg")
    assert _thumb_pixel(client, "a01")[0] > 200                      # red = automatic

    r = client.patch("/api/staff/products/a01", headers=PIN, json={"thumb": "hr_b.jpg"})
    assert r.status_code == 200 and r.json()["thumb"] == "hr_b.jpg"
    assert _thumb_pixel(client, "a01")[2] > 200                      # blue = chosen
    from app.catalog import load_catalog
    assert load_catalog(config.CATALOG_CSV)["a01"].thumb == "hr_b.jpg"   # persisted in catalog.csv

    assert client.patch("/api/staff/products/a01", headers=PIN, json={"thumb": "nope.jpg"}).status_code == 400
    assert client.patch("/api/staff/products/a01", headers=PIN, json={"thumb": "../x.jpg"}).status_code == 400
    assert _thumb_pixel(client, "a01")[2] > 200                      # a refused change keeps the old choice

    (d / "hr_b.jpg").unlink()                                        # chosen photo deleted -> automatic again
    assert _thumb_pixel(client, "a01")[0] > 200

    client.patch("/api/staff/products/a01", headers=PIN, json={"thumb": ""})
    assert main.state["catalog"]["a01"].thumb == ""
    assert client.patch("/api/staff/products/a01", headers=PIN, json={"name": "Apple 2"}).json()["thumb"] == ""


def test_rebuild_uses_the_configured_refs_and_cache(client):
    """/api/rebuild embeds the configured refs folder and writes the configured cache (not the real data/ one)."""
    d = config.REFS_DIR / "a01"
    d.mkdir()
    Image.new("RGB", (80, 80), (255, 0, 0)).save(d / "site.jpg")
    assert client.post("/api/rebuild", headers=PIN).json() == {"products_with_refs": 1}
    assert config.GALLERY_CACHE.exists() and config.GALLERY_CACHE.parent == config.REFS_DIR.parent
    assert set(main.state["gallery"].labels) == {"a01"}


def test_uploaded_product_picture_becomes_site_photo_and_thumbnail(client):
    """An uploaded picture is stored in refs as site.jpg (gallery + thumbnail); uploading again replaces it."""
    f = lambda c: {"file": ("p.jpg", _jpeg(c), "image/jpeg")}
    assert client.put("/api/staff/products/a01/site-photo", files=f((255, 0, 0))).status_code == 401

    r = client.put("/api/staff/products/a01/site-photo", headers=PIN, files=f((255, 0, 0)))
    assert r.status_code == 200 and r.json()["thumb"] == "site.jpg" and r.json()["real_photos"] == 0
    assert (config.REFS_DIR / "a01" / "site.jpg").is_file()
    assert set(main.state["gallery"].labels) == {"a01"}                       # usable for matching like any ref
    assert [x["kind"] for x in client.get("/api/staff/refs/a01", headers=PIN).json()] == ["site"]
    assert _thumb_pixel(client, "a01")[0] > 200                               # red on the card

    n = len(main.state["gallery"].labels)
    (config.REFS_DIR / "a01" / "site.png").write_bytes(_jpeg())               # an older site photo, other extension
    client.post("/api/rebuild", headers=PIN)
    r = client.put("/api/staff/products/a01/site-photo", headers=PIN, files=f((0, 0, 255)))
    assert r.status_code == 200
    assert [x.name for x in config.REFS_DIR.joinpath("a01").iterdir()] == ["site.jpg"]   # old site.* photos are gone
    assert len(main.state["gallery"].labels) == n                             # and so are their vectors
    assert _thumb_pixel(client, "a01")[2] > 200                               # now blue

    assert client.put("/api/staff/products/zz9/site-photo", headers=PIN, files=f((0, 0, 0))).status_code == 400
    assert client.put("/api/staff/products/a01/site-photo", headers=PIN,
                      files={"file": ("x.jpg", b"not an image", "image/jpeg")}).status_code == 400


def test_preview_shows_boxes_and_saves_nothing(client):
    """The preview lists boxes biggest first and leaves no file and no gallery vectors behind."""
    r = client.post("/api/staff/ref/preview", headers=PIN, files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 200
    d = r.json()
    assert (d["width"], d["height"]) == (400, 300) and len(d["boxes"]) == 2
    big, small = (b["box"] for b in d["boxes"])
    assert (big[2] - big[0]) > (small[2] - small[0])
    assert not list(config.REFS_DIR.rglob("*.jpg")) and len(main.state["gallery"].labels) == 0
    assert client.post("/api/staff/ref/preview", files={"file": ("x.jpg", _jpeg(), "image/jpeg")}).status_code == 401


def test_hr_confirmed_box_is_the_one_cropped(client):
    """When HR picks a box, exactly that region is saved (not the biggest one)."""
    r = client.post("/api/staff/ref", headers=PIN, files={"file": ("x.jpg", _jpeg(), "image/jpeg")},
                    data={"product_id": "a01", "x0": 80, "y0": 60, "x1": 120, "y1": 90})
    assert r.status_code == 200 and r.json()["auto_cropped"] is False
    with Image.open(config.REFS_DIR / "a01" / r.json()["file"]) as im:
        assert im.width < 60 and im.height < 45   # the small 40x30 box + padding


def test_bad_hr_box_is_refused(client):
    """A partial, tiny or non-finite box is a 400 and nothing is saved."""
    f = {"file": ("x.jpg", _jpeg(), "image/jpeg")}
    for extra in ({"x0": 10, "y0": 10}, {"x0": 10, "y0": 10, "x1": 12, "y1": 12},
                  {"x0": "nan", "y0": 0, "x1": 100, "y1": 100}):
        r = client.post("/api/staff/ref", headers=PIN, files=f, data={"product_id": "a01", **extra})
        assert r.status_code == 400
    assert not list(config.REFS_DIR.rglob("*.jpg")) and len(main.state["gallery"].labels) == 0


def test_photo_without_a_detected_product_is_not_saved(client):
    """No box given and nothing detected -> 422; the whole photo is never kept as a reference."""
    class Nothing:
        def detect(self, image, threshold=None, max_area=0.6):
            return []

    main.state["detector"] = Nothing()
    r = client.post("/api/staff/ref", headers=PIN, data={"product_id": "a01"},
                    files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 422
    assert not list(config.REFS_DIR.rglob("*.jpg")) and len(main.state["gallery"].labels) == 0


def test_live_reference_is_trimmed_like_the_startup_build(client):
    """A photo added at runtime is embedded border-trimmed, the same as Gallery.build() does."""
    seen = []

    class Recording(FakeEmbedder):
        def embed(self, images, batch_size=16):
            seen.extend(images)
            return super().embed(images)

    main.state["embedder"] = Recording()
    im = Image.new("RGB", (400, 400), "white")
    im.paste(Image.new("RGB", (100, 100), (200, 30, 30)), (150, 150))   # product on a plain white border
    main._add_reference("a01", im, "hr_test.jpg")
    assert seen[0].width < 200 and seen[0].height < 200   # first augmentation = trimmed original
    with Image.open(config.REFS_DIR / "a01" / "hr_test.jpg") as saved:
        assert saved.size == (400, 400)                  # the saved file itself stays untouched


def test_ref_file_paths_cannot_escape(client):
    """File names with path tricks or unknown products are refused."""
    assert client.get("/api/staff/refimg/a01/..%5Csecret", headers=PIN).status_code in (400, 404)
    assert client.delete("/api/staff/ref/zz9/x.jpg", headers=PIN).status_code == 400


def test_buyer_correction_waits_for_admin(client):
    """A buyer correction is queued (not used) until the admin approves, possibly with another label."""
    scan = client.post("/api/scan", files={"file": ("s.jpg", _jpeg(), "image/jpeg")}).json()
    form = {"scan_id": scan["scan_id"], "product_id": "b01", "predicted": "a01",
            "x0": 10, "y0": 10, "x1": 200, "y1": 200}
    assert client.post("/api/feedback", data=form).status_code == 200
    # not in the gallery yet
    assert len(main.state["gallery"].labels) == 0
    [p] = client.get("/api/staff/pending", headers=PIN).json()
    assert (p["proposed"], p["predicted"]) == ("b01", "a01")

    # admin overrides the label on approve
    r = client.post(f"/api/staff/pending/{p['id']}/approve", headers=PIN, data={"product_id": "a01"})
    assert r.status_code == 200
    assert set(main.state["gallery"].labels) == {"a01"}
    assert list((config.REFS_DIR / "a01").glob("fb_*.jpg"))
    assert client.get("/api/staff/pending", headers=PIN).json() == []


def test_reject_removes_pending(client):
    """Rejecting a queued correction deletes its files."""
    scan = client.post("/api/scan", files={"file": ("s.jpg", _jpeg(), "image/jpeg")}).json()
    client.post("/api/feedback", data={"scan_id": scan["scan_id"], "product_id": "b01",
                                       "x0": 0, "y0": 0, "x1": 100, "y1": 100})
    [p] = client.get("/api/staff/pending", headers=PIN).json()
    assert client.post(f"/api/staff/pending/{p['id']}/reject", headers=PIN).status_code == 200
    assert not list(config.PENDING_DIR.iterdir())


def test_log_appends_and_validates(client):
    """/api/log appends one JSON line and rejects unknown product ids."""
    entry = {"scan_id": "0123456789ab", "added": ["b01"],
             "detected": [{"box": [0, 0, 1, 1], "predicted": "a01", "final": "a01"},
                          {"box": [0, 0, 1, 1], "predicted": None, "final": None}]}
    assert client.post("/api/log", json=entry).status_code == 200
    line = json.loads(config.LOG_FILE.read_text(encoding="utf-8").splitlines()[0])
    assert line["added"] == ["b01"] and len(line["detected"]) == 2
    bad = {**entry, "added": ["zzz"]}
    assert client.post("/api/log", json=bad).status_code == 400


def test_staff_page_served_without_html_extension(client):
    """/staff/ serves the staff page and /staff redirects to it."""
    r = client.get("/staff/")
    assert r.status_code == 200 and "FitJai Staff" in r.text
    r = client.get("/staff", follow_redirects=False)
    assert r.status_code in (301, 307, 308) and r.headers["location"].endswith("/staff/")


# --- product management -----------------------------------------------------------------------
from app.catalog import load_catalog  # noqa: E402

JSON = {**PIN, "Content-Type": "application/json"}


def test_create_product_gets_next_id_and_is_saved(client):
    """New products get the next SKU, are trimmed, saved to CSV, and validated."""
    main.state["catalog"]["0005"] = Product("0005", "Old", 5, "snack")
    r = client.post("/api/staff/products", headers=PIN, json={"name": " New chips ", "price": 12, "category": "snack"})
    assert r.status_code == 200 and r.json()["id"] == "0006" and r.json()["name"] == "New chips"
    saved = load_catalog(config.CATALOG_CSV)
    assert saved["0006"].price == 12 and not saved["0006"].hidden
    assert client.post("/api/staff/products", headers=PIN,
                       json={"name": "x", "price": 1, "category": "toys"}).status_code == 400
    assert client.post("/api/staff/products", headers=PIN,
                       json={"name": "x", "price": -1, "category": "snack"}).status_code == 422
    assert client.post("/api/staff/products", json={"name": "x", "price": 1, "category": "snack"}).status_code == 401


def test_edit_price_and_hide(client):
    """Editing changes only given fields; hidden products leave the buyer catalog but stay for staff."""
    r = client.patch("/api/staff/products/a01", headers=PIN, json={"price": 11.5})
    assert r.json()["price"] == 11.5 and r.json()["name"] == "Apple"
    client.patch("/api/staff/products/a01", headers=PIN, json={"hidden": True})
    assert load_catalog(config.CATALOG_CSV)["a01"].hidden
    # hidden: gone from the buyer catalog, still listed for staff
    assert [p["id"] for p in client.get("/api/catalog").json()] == ["b01"]
    assert {p["id"] for p in client.get("/api/staff/products", headers=PIN).json()} == {"a01", "b01"}


def test_hidden_product_is_never_guessed(client):
    """Once hidden, a product disappears from scan candidates even if its photos match best."""
    g = main.state["gallery"]
    g.add(np.tile(np.array([[1.0, 0.0]], np.float32), (3, 1)), "a01", "a01/x.jpg")
    g.add(np.tile(np.array([[0.8, 0.6]], np.float32), (3, 1)), "b01", "b01/y.jpg")
    scan = client.post("/api/scan", files={"file": ("s.jpg", _jpeg(), "image/jpeg")}).json()
    assert scan["items"][0]["candidates"][0]["id"] == "a01"
    client.patch("/api/staff/products/a01", headers=PIN, json={"hidden": True})
    scan = client.post("/api/scan", files={"file": ("s.jpg", _jpeg(), "image/jpeg")}).json()
    assert all(c["id"] != "a01" for it in scan["items"] for c in it["candidates"])


def test_delete_only_unused_and_id_not_reused(client):
    # used product (has an HR photo) cannot be deleted
    """Products with real photos can't be deleted; deleted ids are never handed out again."""
    client.post("/api/staff/ref", headers=PIN, data={"product_id": "a01"},
                files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
    r = client.delete("/api/staff/products/a01", headers=PIN)
    assert r.status_code == 409 and "รูปจริง" in r.json()["detail"]

    new = client.post("/api/staff/products", headers=PIN,
                      json={"name": "Typo", "price": 9, "category": "drink"}).json()["id"]
    assert new == "0001"
    assert client.delete(f"/api/staff/products/{new}", headers=PIN).status_code == 200
    assert new not in load_catalog(config.CATALOG_CSV)
    again = client.post("/api/staff/products", headers=PIN,
                        json={"name": "Real", "price": 9, "category": "drink"}).json()["id"]
    assert again == "0002"   # 0001 is retired, never handed out again


def test_product_used_in_log_cannot_be_deleted(client):
    """A product that appears in the checkout log can't be deleted."""
    client.post("/api/log", json={"detected": [], "added": ["b01"]})
    r = client.delete("/api/staff/products/b01", headers=PIN)
    assert r.status_code == 409 and "log" in r.json()["detail"]


def test_changing_category_keeps_id(client):
    """Changing category keeps the id and its photos; ids are one sequence across categories."""
    pid = client.post("/api/staff/products", headers=PIN,
                      json={"name": "Juice", "price": 10, "category": "snack"}).json()["id"]
    r = client.patch(f"/api/staff/products/{pid}", headers=PIN, json={"category": "drink"})
    assert r.json()["id"] == pid and r.json()["category"] == "drink"
    # the gallery is keyed by id, so photos still belong to it
    client.post("/api/staff/ref", headers=PIN, data={"product_id": pid},
                files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
    assert pid in main.state["gallery"].product_ids
    nxt = client.post("/api/staff/products", headers=PIN,
                      json={"name": "Tea", "price": 5, "category": "drink"}).json()["id"]
    assert int(nxt) == int(pid) + 1   # one running sequence for every category


def test_log_quantity_validated(client):
    """qty is stored in the log and must be at least 1."""
    ok = {"detected": [{"box": [0, 0, 1, 1], "predicted": "a01", "final": "a01", "qty": 2}], "added": []}
    assert client.post("/api/log", json=ok).status_code == 200
    assert json.loads(config.LOG_FILE.read_text(encoding="utf-8").splitlines()[-1])["detected"][0]["qty"] == 2
    bad = {"detected": [{"box": [0, 0, 1, 1], "predicted": "a01", "final": "a01", "qty": 0}], "added": []}
    assert client.post("/api/log", json=bad).status_code == 422


# --- promotions ---------------------------------------------------------------------------------

def _promo(**kw):
    """Helper: a valid discount-promotion request body; override fields with kwargs."""
    return {"name": "โค้กลด", "kind": "discount", "discount_type": "amount", "value": 2,
            "products": ["a01"], "categories": [], **kw}


def test_promo_crud_and_quote(client):
    """Create -> shows in catalog offer and quote -> disable -> full price -> delete."""
    assert client.post("/api/staff/promos", json=_promo()).status_code == 401
    r = client.post("/api/staff/promos", headers=PIN, json=_promo())
    assert r.status_code == 200
    pr = r.json()
    assert pr["status"] == "active" and pr["label"] == "ลด 2฿" and pr["product_count"] == 1
    assert json.loads(config.PROMOS_FILE.read_text(encoding="utf-8"))[0]["id"] == pr["id"]

    # buyer side: price list shows the offer, quote applies it
    a = next(p for p in client.get("/api/catalog").json() if p["id"] == "a01")
    assert a["offer"]["discount"]["price"] == 8 and a["offer"]["discount"]["percent"] == 20
    q = client.post("/api/quote", json={"items": [{"key": 1, "id": "a01", "qty": 2}, {"key": 2, "id": "b01"}]}).json()
    assert (q["subtotal"], q["discount"], q["total"]) == (40, 4, 36)

    # switch it off → back to full price
    r = client.put(f"/api/staff/promos/{pr['id']}", headers=PIN, json=_promo(enabled=False))
    assert r.json()["status"] == "off"
    assert client.post("/api/quote", json={"items": [{"key": 1, "id": "a01"}]}).json()["total"] == 10

    assert client.delete(f"/api/staff/promos/{pr['id']}", headers=PIN).status_code == 200
    assert client.get("/api/staff/promos", headers=PIN).json() == []


def test_promo_validation(client):
    """Invalid promotion bodies are rejected with 400."""
    bad = [
        _promo(products=[]),                                  # no target
        _promo(products=["zzz"]),                             # unknown product
        _promo(discount_type="percent", value=150),           # > 100%
        _promo(kind="buy_get"),                               # missing buy/get
        _promo(start="2026-12-02T00:00", end="2026-12-01T00:00"),
        _promo(time_from="10:00"),                            # half a time window
        _promo(time_from="25:00", time_to="26:00"),
    ]
    for body in bad:
        assert client.post("/api/staff/promos", headers=PIN, json=body).status_code == 400, body


def test_promo_overlap_warning(client):
    """Two promotions touching the same product report each other as overlapping."""
    client.post("/api/staff/promos", headers=PIN, json=_promo(name="A"))
    r = client.post("/api/staff/promos", headers=PIN,
                    json={"name": "B", "kind": "buy_get", "buy": 1, "get": 1, "categories": ["snack"]})
    assert r.json()["overlaps"] == ["A"]   # a01 is a snack, so both promos touch it


# --- skipping photos the same page already replaced --------------------------------------------

def test_scan_superseded_by_newer_photo(client):
    """A photo older than the newest one from the same page is skipped (409); others run."""
    main.latest_scan.clear()
    photo = lambda: {"file": ("s.jpg", _jpeg(), "image/jpeg")}  # noqa: E731
    cid = "page12345"
    main._register_scan(cid, 5)                       # page already sent photo #5
    r = client.post("/api/scan", files=photo(), data={"client_id": cid, "seq": 4})
    assert r.status_code == 409 and r.json()["detail"] == "superseded"
    assert client.post("/api/scan", files=photo(), data={"client_id": cid, "seq": 6}).status_code == 200
    assert client.post("/api/scan", files=photo()).status_code == 200          # old clients: no id
    assert client.post("/api/scan", files=photo(), data={"client_id": "x", "seq": 1}).status_code == 200  # bad id ignored


def test_register_scan_never_lowers_and_is_bounded(monkeypatch):
    """Out-of-order arrivals keep the highest seq; the table forgets the oldest pages."""
    main.latest_scan.clear()
    main._register_scan("pageAAAAA", 3)
    main._register_scan("pageAAAAA", 2)
    assert main.latest_scan["pageAAAAA"] == 3 and main._is_superseded("pageAAAAA", 2)
    monkeypatch.setattr(main, "MAX_CLIENTS", 2)
    main._register_scan("pageBBBBB", 1)
    main._register_scan("pageCCCCC", 1)
    assert list(main.latest_scan) == ["pageBBBBB", "pageCCCCC"]
