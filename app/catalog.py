"""Product catalog: the list of items, their prices and categories (data/catalog.csv).

The CSV is the single source of truth for prices. Products are referenced everywhere
(reference photos, logs, promotions) by their 4-digit SKU `id`, which never changes.
The staff page edits the catalog through save_catalog(); nothing else writes it.
"""
import csv
import os
from dataclasses import asdict, dataclass
from pathlib import Path

# Column order written to catalog.csv.
FIELDS = ["id", "name", "price", "category", "hidden", "thumb"]
# Allowed values of the `category` column (also the groups shown to buyers).
CATEGORIES = ("snack", "drink", "supplement")


@dataclass(frozen=True)
class Product:
    """One sellable item. Immutable: edits create a new Product and swap the whole catalog dict."""

    id: str
    name: str
    price: float
    category: str
    hidden: bool = False   # no longer sold: kept for history/photos, but not shown or matched
    thumb: str = ""        # file in data/refs/<id>/ shown as the card picture; "" = automatic (website photo first)

    def to_dict(self):
        """Plain dict of all fields, ready for JSON responses."""
        return asdict(self)


def load_catalog(path: Path) -> dict[str, Product]:
    """Read catalog.csv into {id: Product}, keeping file order.

    Blank-id rows are skipped; a duplicate id raises ValueError. The `hidden` column is optional
    (older files lack it) and counts as true for "1", "true" or "yes". `thumb` is optional too.
    """
    products: dict[str, Product] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"].strip()
            if not pid:
                continue
            if pid in products:
                raise ValueError(f"duplicate product id in catalog: {pid}")
            products[pid] = Product(
                id=pid,
                name=row["name"].strip(),
                price=float(row["price"]),
                category=row.get("category", "").strip(),
                hidden=(row.get("hidden") or "").strip().lower() in ("1", "true", "yes"),
                thumb=(row.get("thumb") or "").strip(),
            )
    return products


def save_catalog(path: Path, products: dict[str, Product]):
    """Write atomically (temp file + rename) so a crash never leaves a half-written catalog.

    UTF-8 with BOM so Excel shows Thai correctly if someone opens the file.
    """
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for p in products.values():
            price = int(p.price) if float(p.price).is_integer() else p.price
            w.writerow({"id": p.id, "name": p.name, "price": price, "category": p.category,
                        "hidden": "1" if p.hidden else "", "thumb": p.thumb})
    os.replace(tmp, path)


def next_product_id(existing: set[str], retired: set[str]) -> str:
    """Next SKU: a 4-digit running number (0001, 0002, ...), never reusing one ever handed out.

    The id says nothing about the category (that's the `category` column), so a product can
    change category without changing its id.
    """
    nums = [int(pid) for pid in existing | retired if pid.isdigit()]
    return f"{(max(nums) + 1 if nums else 1):04d}"
