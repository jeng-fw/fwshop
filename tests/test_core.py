"""Unit tests for catalog, gallery matching, detector box filtering, decide() and the report.

Fast: no models are downloaded or run.
"""
import numpy as np
import pytest

from app import config
from app.catalog import load_catalog
from app.detector import _drop_contained
from app.recognizer import Gallery


def test_catalog_loads_and_ids_unique():
    """The real catalog.csv loads, has enough products, positive prices and the 3 categories."""
    cat = load_catalog(config.CATALOG_CSV)
    assert len(cat) >= 60
    assert all(p.price > 0 for p in cat.values())
    assert {p.category for p in cat.values()} == {"snack", "drink", "supplement"}


def test_catalog_rejects_duplicates(tmp_path):
    """A duplicated product id in the CSV is an error, not silently overwritten."""
    f = tmp_path / "c.csv"
    f.write_text("id,name,price,category\na,x,1,snack\na,y,2,snack\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_catalog(f)


def _unit(v):
    """Helper: normalise a vector to length 1 (like real embeddings)."""
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_gallery_match_one_entry_per_product_best_first():
    """match() returns each product once (its best photo), sorted by similarity."""
    vecs = np.stack([_unit([1, 0, 0]), _unit([0.9, 0.1, 0]), _unit([0, 1, 0]), _unit([0, 0, 1])])
    g = Gallery(vecs, np.array(["a", "a", "b", "c"]))
    [res] = g.match(_unit([1, 0.05, 0])[None, :], top_k=3)
    ids = [pid for pid, _ in res]
    assert ids[0] == "a"
    assert len(ids) == len(set(ids)) == 3
    assert res[0][1] >= res[1][1] >= res[2][1]


def test_gallery_empty_returns_no_candidates():
    """An empty gallery gives no candidates instead of crashing."""
    g = Gallery(np.zeros((0, 3), np.float32), np.array([], dtype="<U32"))
    assert g.match(_unit([1, 0, 0])[None, :]) == [[]]


def test_drop_contained_removes_label_inside_bottle():
    """A box mostly inside a bigger box (a label on a bottle) is dropped."""
    dets = [{"box": [0, 0, 100, 300], "score": 0.9}, {"box": [10, 100, 90, 200], "score": 0.5},
            {"box": [200, 0, 300, 100], "score": 0.4}]
    kept = _drop_contained(dets)
    assert sorted(d["box"] for d in kept) == [[0, 0, 100, 300], [200, 0, 300, 100]]


def test_drop_contained_keeps_bottle_when_label_scores_higher():
    """The bigger box wins even if the inner box has the higher score."""
    dets = [{"box": [10, 100, 90, 200], "score": 0.9}, {"box": [0, 0, 100, 300], "score": 0.3}]
    assert [d["box"] for d in _drop_contained(dets)] == [[0, 0, 100, 300]]


# --- background trimming of catalog photos -------------------------------------------------
from PIL import Image  # noqa: E402

from app.recognizer import trim_background  # noqa: E402


def test_trim_background_cuts_white_margin():
    """Catalog photos are cropped to the product, removing the white margin."""
    im = Image.new("RGB", (400, 400), (255, 255, 255))
    im.paste((200, 30, 30), (150, 100, 250, 300))  # a 100x200 "bottle"
    out = trim_background(im)
    assert 100 <= out.width <= 110 and 200 <= out.height <= 215


def test_trim_background_leaves_real_photo_alone():
    """Photos without a plain border (corners differ) are not cropped."""
    im = Image.new("RGB", (100, 100), (255, 255, 255))
    im.paste((0, 0, 0), (0, 0, 50, 50))  # corners disagree → not a plain backdrop
    assert trim_background(im).size == (100, 100)


# --- accept / ask / drop decision -------------------------------------------------------------
from app.main import decide  # noqa: E402


def _c(pid, sim, price):
    """Helper: build one candidate dict as /api/scan produces it."""
    return {"id": pid, "similarity": sim, "price": price}


def test_decide_background_when_nothing_matches():
    """No candidates, or a best match below REJECT_THRESHOLD, means background."""
    assert decide([]) == "background"
    assert decide([_c("a", config.REJECT_THRESHOLD - 0.01, 10)]) == "background"


def test_decide_unsure_when_weak():
    """A best match below MATCH_THRESHOLD asks the buyer."""
    assert decide([_c("a", config.MATCH_THRESHOLD - 0.01, 10), _c("b", 0.1, 10)]) == "unsure"


def test_decide_close_runner_up_depends_on_price():
    """Close top-2: ask if prices differ, accept if the bill is the same either way."""
    hi = config.MATCH_THRESHOLD + 0.2
    close = hi - config.MARGIN_THRESHOLD / 2
    assert decide([_c("a", hi, 10), _c("b", close, 12)]) == "unsure"
    assert decide([_c("a", hi, 15), _c("b", close, 15)]) == "price_safe"


def test_decide_confident_with_clear_winner():
    """A strong, clearly separated best match is accepted."""
    hi = config.MATCH_THRESHOLD + 0.2
    assert decide([_c("a", hi, 10), _c("b", hi - 0.3, 12)]) == "confident"


# --- gallery add / remove by source photo -----------------------------------------------------

def test_gallery_add_and_remove_by_source():
    """Vectors added for one photo can be removed again by that photo's source name."""
    g = Gallery(np.zeros((0, 3), np.float32), np.array([], dtype="<U32"))
    g.add(np.stack([_unit([1, 0, 0])] * 3), "a", "a/x.jpg")
    g.add(np.stack([_unit([0, 1, 0])] * 2), "b", "b/y.jpg")
    assert len(g.labels) == 5
    assert g.remove("a/x.jpg") == 3
    assert g.labels.tolist() == ["b", "b"] and g.vectors.shape == (2, 3)


# --- accuracy report ----------------------------------------------------------------------------
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("accuracy_report", config.ROOT / "tools" / "accuracy_report.py")
accuracy_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(accuracy_report)


def test_accuracy_report_counts():
    """The report classifies correct / wrong / asked / false box / missed items and scan totals."""
    prices = {"a": 10, "b": 20, "c": 10}
    entries = [
        {"detected": [{"predicted": "a", "final": "a"}], "added": []},                    # clean
        {"detected": [{"predicted": "a", "final": "c"}], "added": []},                    # wrong, same price
        {"detected": [{"predicted": None, "final": "b"}, {"predicted": "b", "final": None}],
         "added": ["a"]},                                                                  # asked+false+missed
    ]
    c = accuracy_report.summarize(entries, prices)["counts"]
    assert (c["correct"], c["wrong"], c["asked"], c["false_box"], c["missed"]) == (1, 1, 1, 1, 1)
    assert c["scan_clean"] == 1
    assert c["scan_total_ok"] == 2   # the same-price mix-up still shows the right total


# --- catalog save / ids --------------------------------------------------------------------------
from app.catalog import Product, next_product_id, save_catalog  # noqa: E402


def test_catalog_roundtrip_keeps_thai_and_hidden(tmp_path):
    """save_catalog -> load_catalog keeps Thai names and the hidden flag; integer prices stay integers."""
    f = tmp_path / "c.csv"
    prods = {"s01": Product("s01", "ขนม ทดสอบ", 15, "snack"),
             "d01": Product("d01", "น้ำ", 7.5, "drink", hidden=True, thumb="hr_1.jpg")}
    save_catalog(f, prods)
    back = load_catalog(f)
    assert back == prods
    lines = f.read_text(encoding="utf-8-sig").splitlines()
    assert lines[1] == "s01,ขนม ทดสอบ,15,snack,," and lines[2] == "d01,น้ำ,7.5,drink,1,hr_1.jpg"


def test_next_product_id_is_running_number_and_skips_retired():
    """New ids are the next 4-digit number and never reuse a retired id."""
    assert next_product_id(set(), set()) == "0001"
    assert next_product_id({"0001", "0009", "s05"}, set()) == "0010"   # non-numeric ids ignored
    assert next_product_id({"0001"}, {"0002"}) == "0003"


def test_accuracy_report_counts_extra_pieces_as_missed():
    """Raising qty on a detected box counts the extra pieces as missed by the detector."""
    c = accuracy_report.summarize(
        [{"detected": [{"predicted": "a", "final": "a", "qty": 3}], "added": []}], {"a": 10})["counts"]
    assert (c["correct"], c["missed"], c["scan_clean"], c["scan_total_ok"]) == (1, 2, 0, 0)
