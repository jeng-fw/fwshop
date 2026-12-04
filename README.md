# FWSHOP checkout (prototype)

ถ่ายรูปกองของที่หยิบจากตู้ แล้วระบบบอกว่ามีอะไรบ้างและต้องจ่ายเท่าไร

## Pipeline

```
photo → OWLv2 (zero-shot, "where are items?") → crop each item
      → DINOv2 embedding → nearest neighbour vs data/refs/<id>/*.jpg → product id
      → price from data/catalog.csv → total
```

- **No training needed.** To add a product, add a row in `data/catalog.csv` and put 1+ photos in `data/refs/<id>/`.
- **HR reference photos.** `/staff/` → "ถ่ายรูปสินค้า": pick a product, shoot it alone from several sides;
  the page draws the detected boxes on the photo, HR confirms which one is the product (or retakes), and only then
  is the crop saved and used immediately. If nothing is detected the photo is not saved. Products with the fewest real photos are listed first.
- **Buyer corrections are reviewed.** When a buyer fixes an item, the crop goes to `data/pending/`. The admin
  approves (optionally with a different product) or rejects it in `/staff/` → "ตรวจ label". Only approved crops become references.
- **Accuracy log.** Every confirmed scan appends guessed-vs-final to `data/logs/checkouts.jsonl`;
  `.venv\Scripts\python tools\accuracy_report.py` summarises it.
- Only the 5 most recent uploaded photos are kept in `data/scans/` (`SCANS_KEEP`); older ones are deleted on each new scan.
  Buyer corrections are cropped from the scan when the buyer confirms and saved separately in `data/pending/`, so they survive.

## Staff page

`/staff/` has three tabs, each with its own URL so the phone's back button works:
`#/products` (HR photos), `#/review` (approve buyer corrections), `#/manage` (add / edit / hide products).

- **Thumbnail:** in a product's edit form, tap one of its photos to use it as the card picture (saved in the `thumb` column of
  `catalog.csv`). "ใช้อัตโนมัติ" goes back to the default (website photo first); if the chosen photo is deleted the default is used.
  You can also upload a product picture (when creating a product, or later in the edit form). It is stored like the website photo,
  as `data/refs/<id>/site.jpg` (replacing the old `site.*`), so it is both the card picture and a reference photo used for matching —
  upload a clean single-product picture, not a cluttered snapshot.
- **Hide** a product that's no longer sold: buyers don't see it and it's never guessed, but its photos and history stay. Unhide to sell it again.
- **Delete** is only allowed for a product that was never used (no real photos, no log entries, nothing pending), e.g. a typo. Deleted ids are kept in `data/retired_ids.txt` and never reused.
- Product ids are 4-digit SKUs (`0001`, `0002`, …) in one running sequence. The id says nothing about
  the category (that's the `category` column), so changing a product's category never changes its id.
- Once you manage products here, treat the staff page as the source of truth: don't edit `data/catalog.csv` by hand while the server runs.

### Promotions (`#/promos`, stored in `data/promotions.json`)

- **ลดราคา**: baht or % off per piece. **ซื้อ X แถม Y**: any mix of the promo's products; the cheapest pieces in each group are free.
- Target whole categories and/or picked products. Schedule with optional start/end, weekdays and a daily time window (server local time).
- A piece gets only the single best promotion for the buyer — no stacking. The staff page warns when promotions overlap.
- Prices are computed on the server (`POST /api/quote`, logic in `app/promotions.py`); buyers see the saving as both baht and %.

Set a PIN so HR can use `/staff/` from a phone; without it the page only works on this PC:

```powershell
$env:STAFF_PIN = "choose-a-pin"; .venv\Scripts\python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Or put `STAFF_PIN=choose-a-pin` (and any other setting from `app/config.py`, e.g. `DETECTOR_MODEL`) in a `.env` file
in the project folder. It is git-ignored and loaded at startup; real environment variables take priority over it.

## Run

```powershell
.venv\Scripts\python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000. From a phone on the same Wi-Fi, use `http://<this-PC-IP>:8000`.
The first start downloads the models (~1 GB).

## Reference photos

- `data/refs/<id>/site.jpg` are the original photos from the FWSHOP Google Site (imported once; the import tools were removed after the switch to SKU ids).
- They are a starting point only. Real photos taken in the office (3–5 per product, different sides) via `/staff/` work much better.
- Ids were migrated from `s01/d01/p01` to `0001…` on 2026-11-26 (one-time script, since removed); the old→new mapping is in `data/id_map.csv`.

## Tuning (env vars, see `app/config.py`)

| var | default | meaning |
|---|---|---|
| `DETECTOR_MODEL` | `google/owlv2-base-patch16-ensemble` | `google/owlvit-base-patch32` is faster but less accurate |
| `DETECT_THRESHOLD` | 0.15 | lower = finds more items, more false boxes |
| `REJECT_THRESHOLD` | 0.32 | below this similarity a box is background (screen, cable…) and dropped |
| `MATCH_THRESHOLD` | 0.5 | below this similarity an item is marked "unsure" and the user picks it |
| `MARGIN_THRESHOLD` | 0.08 | top-2 guesses closer than this and priced differently → "unsure" |

Catalog photos are auto-trimmed of their plain white margin before embedding.

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```
