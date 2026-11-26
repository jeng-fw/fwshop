"""Unit tests for app/promotions.py: schedules, discounts, buy-get deals, labels.

NOW is a fixed Friday noon so the results don't depend on when the tests run.
"""
from datetime import datetime

from app.catalog import Product
from app.promotions import is_active, label, product_offer, quote, status

CAT = {
    "0001": Product("0001", "Coke", 8, "drink"),
    "0002": Product("0002", "Pepsi", 8, "drink"),
    "0003": Product("0003", "Juice", 13, "drink"),
    "0004": Product("0004", "Chips", 10, "snack"),
}
NOW = datetime(2026, 11, 27, 12, 0)   # a Friday


def disc(pid="x", value=2, dtype="amount", products=(), categories=(), **kw):
    """Helper: a discount promotion dict (defaults: 2 baht off, no targets); override with kwargs."""
    return {"id": pid, "name": pid, "kind": "discount", "discount_type": dtype, "value": value,
            "products": list(products), "categories": list(categories), "enabled": True, **kw}


def bogo(pid="b", buy=1, get=1, products=(), categories=(), **kw):
    """Helper: a buy-X-get-Y promotion dict (defaults: 1+1, no targets); override with kwargs."""
    return {"id": pid, "name": pid, "kind": "buy_get", "buy": buy, "get": get,
            "products": list(products), "categories": list(categories), "enabled": True, **kw}


def line(q, key):
    """Helper: the quote line for one row key."""
    return next(ln for ln in q["lines"] if ln["key"] == key)


# --- schedule ---------------------------------------------------------------------------------

def test_status_date_range_and_switch():
    """Start/end bounds and the on/off switch decide the status."""
    p = disc(start="2026-11-27T00:00", end="2026-11-28T00:00")
    assert status(p, NOW) == "active"
    assert status(p, datetime(2026, 11, 26, 23, 59)) == "scheduled"
    assert status(p, datetime(2026, 11, 28, 0, 0)) == "expired"
    assert status({**p, "enabled": False}, NOW) == "off"


def test_status_weekdays_and_daily_window():
    """Weekday and daily time windows, including one that crosses midnight."""
    p = disc(days=[4], time_from="11:00", time_to="13:00")          # Fridays 11–13
    assert is_active(p, NOW)
    assert status(p, datetime(2026, 11, 27, 13, 0)) == "waiting"
    assert status(p, datetime(2026, 11, 26, 12, 0)) == "waiting"     # Thursday
    night = disc(time_from="22:00", time_to="02:00")                 # crosses midnight
    assert is_active(night, datetime(2026, 11, 27, 23, 0))
    assert is_active(night, datetime(2026, 11, 27, 1, 0))
    assert not is_active(night, datetime(2026, 11, 27, 12, 0))


# --- discounts --------------------------------------------------------------------------------

def test_amount_and_percent_discounts():
    """Baht-off and %-off discounts produce the right totals and percent."""
    q = quote([(1, "0001", 2)], CAT, [disc(value=2, products=["0001"])], NOW)
    assert (q["subtotal"], q["discount"], q["total"]) == (16, 4, 12)
    assert line(q, 1)["percent"] == 25
    q = quote([(1, "0003", 1)], CAT, [disc(value=10, dtype="percent", categories=["drink"])], NOW)
    assert q["total"] == 11.7 and line(q, 1)["discount"] == 1.3


def test_best_single_promo_no_stacking():
    """With two discounts on one product only the bigger saving is applied."""
    promos = [disc("a", 2, products=["0003"]), disc("b", 50, "percent", categories=["drink"])]
    q = quote([(1, "0003", 1)], CAT, promos, NOW)
    assert q["discount"] == 6.5 and [p["id"] for p in line(q, 1)["promos"]] == ["b"]


def test_discount_never_below_zero_and_inactive_ignored():
    """A discount can't make a price negative; disabled promotions are ignored."""
    q = quote([(1, "0004", 1)], CAT, [disc(value=50, products=["0004"])], NOW)
    assert q["total"] == 0
    q = quote([(1, "0004", 1)], CAT, [disc(value=5, products=["0004"], enabled=False)], NOW)
    assert q["total"] == 10


# --- buy X get Y ----------------------------------------------------------------------------

def test_one_get_one_same_product():
    """1+1 on 3 pieces of one product: one pair is discounted, the third pays full price."""
    q = quote([(1, "0001", 3)], CAT, [bogo(products=["0001"])], NOW)
    assert q["total"] == 16 and line(q, 1)["discount"] == 8     # 3 pieces: one pair + one full price


def test_one_get_one_mixed_rows_cheapest_free():
    """1+1 across different products frees the cheaper piece; the paid row still shows the deal."""
    q = quote([(1, "0003", 1), (2, "0001", 1)], CAT, [bogo(categories=["drink"])], NOW)
    assert q["total"] == 13
    assert line(q, 2)["discount"] == 8 and line(q, 1)["discount"] == 0
    assert line(q, 1)["promos"][0]["label"] == "ซื้อ 1 แถม 1"     # paid piece still shows the deal


def test_deal_only_used_when_better_than_discount():
    # 90% off beats 1+1 (which saves 8 of 16) → discount wins
    """A buy-get deal is used only when it saves more than the pieces' own discounts."""
    promos = [bogo(products=["0001"]), disc("d", 90, "percent", products=["0001"])]
    q = quote([(1, "0001", 2)], CAT, promos, NOW)
    assert q["discount"] == 14.4
    # 1 baht off loses to 1+1
    promos = [bogo(products=["0001"]), disc("d", 1, products=["0001"])]
    assert quote([(1, "0001", 2)], CAT, promos, NOW)["discount"] == 8


def test_unknown_products_skipped():
    """Unknown product ids are ignored instead of breaking the quote."""
    q = quote([(1, "9999", 1), (2, "0004", 1)], CAT, [], NOW)
    assert q["total"] == 10 and len(q["lines"]) == 1


# --- labels / price-list offer -------------------------------------------------------------

def test_labels_and_offer():
    """Labels read naturally and product_offer() reports the best discount plus any deals."""
    assert label(disc(value=2)) == "ลด 2฿" and label(disc(value=12.5, dtype="percent")) == "ลด 12.5%"
    assert label(bogo(buy=2, get=1)) == "ซื้อ 2 แถม 1"
    off = product_offer(CAT["0001"], [disc(value=2, products=["0001"]), bogo(categories=["drink"])], NOW)
    assert off["discount"] == {"id": "x", "name": "x", "label": "ลด 2฿", "price": 6, "saved": 2, "percent": 25}
    assert [d["label"] for d in off["deals"]] == ["ซื้อ 1 แถม 1"]
    assert product_offer(CAT["0004"], [disc(products=["0001"])], NOW) is None
