"""Promotions: when they apply, and what a basket costs with them.

Two kinds:
  discount  — each piece is cheaper: `value` baht off ("amount") or `value` % off ("percent")
  buy_get   — buy `buy` + get `get` free (1 แถม 1 = buy 1, get 1). Any mix of the promo's
              products counts; in each group the cheapest pieces are the free ones.

Rules:
  * A piece gets at most ONE promotion — whichever saves the buyer the most. No stacking.
  * A promo targets products by id and/or whole categories.
  * Schedule: optional start/end datetime, optional weekdays (0=Mon … 6=Sun) and an optional
    daily time window ("HH:MM"–"HH:MM", may cross midnight). Times are this server's local time.
"""
import json
import os
from datetime import datetime
from pathlib import Path

KINDS = ("discount", "buy_get")
DISCOUNT_TYPES = ("amount", "percent")


# --- storage ------------------------------------------------------------------------------------

def load_promos(path: Path) -> list[dict]:
    """Read the promotions list from JSON; a missing file means no promotions."""
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def save_promos(path: Path, promos: list[dict]):
    """Write the promotions list atomically (temp file + rename)."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(promos, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# --- when -----------------------------------------------------------------------------------------

def _dt(s: str | None) -> datetime | None:
    """Parse an ISO datetime string ("2026-12-01T09:00"); empty/None -> None."""
    return datetime.fromisoformat(s) if s else None


def status(p: dict, now: datetime) -> str:
    """off | scheduled (not started yet) | expired | active | waiting (in range, outside day/time window)."""
    if not p.get("enabled", True):
        return "off"
    start, end = _dt(p.get("start")), _dt(p.get("end"))
    if start and now < start:
        return "scheduled"
    if end and now >= end:
        return "expired"
    days = p.get("days") or []
    if days and now.weekday() not in days:
        return "waiting"
    tf, tt = p.get("time_from"), p.get("time_to")
    if tf and tt:
        t = now.strftime("%H:%M")
        inside = tf <= t < tt if tf <= tt else (t >= tf or t < tt)   # window may cross midnight
        if not inside:
            return "waiting"
    return "active"


def is_active(p: dict, now: datetime) -> bool:
    """True when the promotion applies at `now` (shorthand for status(...) == "active")."""
    return status(p, now) == "active"


# --- what -------------------------------------------------------------------------------------------

def applies_to(p: dict, product) -> bool:
    """True if the promotion covers this product (listed by id, or its whole category)."""
    return product.id in (p.get("products") or []) or product.category in (p.get("categories") or [])


def unit_saving(p: dict, price: float) -> float:
    """Baht saved on one piece by a discount promo (never more than the price)."""
    if p["discount_type"] == "amount":
        return round(min(p["value"], price), 2)
    return round(price * min(p["value"], 100) / 100, 2)


def label(p: dict) -> str:
    """Short buyer-facing text for a promotion, e.g. "ลด 2฿", "ลด 10%", "ซื้อ 1 แถม 1"."""
    if p["kind"] == "buy_get":
        return f"ซื้อ {p['buy']} แถม {p['get']}"
    v = p["value"]
    v = int(v) if float(v).is_integer() else v
    return f"ลด {v}฿" if p["discount_type"] == "amount" else f"ลด {v}%"


def product_offer(product, promos: list[dict], now: datetime) -> dict | None:
    """What the price list shows for one product right now: best discount and/or deals."""
    active = [p for p in promos if is_active(p, now) and applies_to(p, product)]
    best = max((p for p in active if p["kind"] == "discount"),
               key=lambda p: unit_saving(p, product.price), default=None)
    deals = [{"id": p["id"], "name": p["name"], "label": label(p)} for p in active if p["kind"] == "buy_get"]
    if not best and not deals:
        return None
    out = {"deals": deals}
    if best:
        saved = unit_saving(best, product.price)
        out["discount"] = {"id": best["id"], "name": best["name"], "label": label(best),
                           "price": round(product.price - saved, 2), "saved": saved,
                           "percent": round(100 * saved / product.price) if product.price else 0}
    return out


# --- how much -------------------------------------------------------------------------------------

def quote(items: list[tuple[int, str, int]], catalog: dict, promos: list[dict], now: datetime) -> dict:
    """Price a basket. items = [(row_key, product_id, qty)]. Returns per-row lines + totals."""
    active = [p for p in promos if is_active(p, now)]
    discounts = [p for p in active if p["kind"] == "discount"]
    deals = [p for p in active if p["kind"] == "buy_get"]

    # one entry per physical piece
    units = []
    for key, pid, qty in items:
        prod = catalog.get(pid)
        if prod is None:
            continue
        best, best_save = None, 0.0
        for p in discounts:
            if applies_to(p, prod):
                s = unit_saving(p, prod.price)
                if s > best_save:
                    best, best_save = p, s
        for _ in range(qty):
            units.append({"key": key, "prod": prod, "price": prod.price,
                          "saving": best_save, "promo": best})

    # buy X get Y: group eligible pieces (priciest first), cheapest in each group free.
    # Use a group only if it beats the discounts those pieces would otherwise get.
    taken = set()
    for p in deals:
        n = p["buy"] + p["get"]
        elig = sorted((i for i, u in enumerate(units) if i not in taken and applies_to(p, u["prod"])),
                      key=lambda i: -units[i]["price"])
        for g in range(0, len(elig) - len(elig) % n, n):
            group = elig[g:g + n]
            free = group[-p["get"]:]
            deal_save = sum(units[i]["price"] for i in free)
            if deal_save <= sum(units[i]["saving"] for i in group):
                continue
            for i in group:
                taken.add(i)
                units[i]["saving"] = units[i]["price"] if i in free else 0.0
                units[i]["promo"] = p

    lines: dict[int, dict] = {}
    for key, pid, qty in items:
        if pid in catalog:
            lines[key] = {"key": key, "id": pid, "qty": qty, "unit_price": catalog[pid].price,
                          "base_total": round(catalog[pid].price * qty, 2), "discount": 0.0, "promos": {}}
    for u in units:
        ln = lines[u["key"]]
        ln["discount"] = round(ln["discount"] + u["saving"], 2)
        p = u["promo"]
        # a paid piece inside a buy-get group still shows the deal it belongs to
        if p and (u["saving"] > 0 or p["kind"] == "buy_get"):
            ln["promos"][p["id"]] = {"id": p["id"], "name": p["name"], "label": label(p)}
    out = []
    for ln in lines.values():
        ln["total"] = round(ln["base_total"] - ln["discount"], 2)
        ln["percent"] = round(100 * ln["discount"] / ln["base_total"]) if ln["base_total"] else 0
        ln["promos"] = list(ln["promos"].values())
        out.append(ln)
    subtotal = round(sum(ln["base_total"] for ln in out), 2)
    discount = round(sum(ln["discount"] for ln in out), 2)
    return {"lines": out, "subtotal": subtotal, "discount": discount, "total": round(subtotal - discount, 2)}
