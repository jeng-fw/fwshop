"""Summarise how well the system did, from data/logs/checkouts.jsonl (written by the buyer page).

Usage:  python tools/accuracy_report.py [--since 2026-12-01]

Caveat: "final" is what the buyer ended with. A buyer who didn't bother to fix a wrong guess
makes the system look better than it is, so treat these numbers as an upper bound.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import config  # noqa: E402
from app.catalog import load_catalog  # noqa: E402


def summarize(entries: list[dict], prices: dict[str, float]) -> dict:
    """Count outcomes over log entries.

    Returns {"counts": Counter, "confusions": Counter}. counts keys: scans, correct, wrong,
    asked, missed, false_box, scan_clean (nothing to fix), scan_total_ok (shown total was right).
    confusions maps (guessed_id, actual_id) -> times. `prices` is {product_id: price}.
    """
    c = Counter()
    confusions = Counter()
    for e in entries:
        c["scans"] += 1
        scan_clean, total_ok = True, True
        guessed_total = final_total = 0.0
        for it in e.get("detected", []):
            pred, final = it.get("predicted"), it.get("final")
            if final is None:
                c["false_box"] += 1          # buyer deleted it: not a product / duplicate box
                scan_clean = False
                if pred:
                    guessed_total += prices.get(pred, 0)
                continue
            qty = it.get("qty", 1)
            final_total += prices.get(final, 0) * qty
            if qty > 1:
                # buyer raised the quantity: the detector found one box for several pieces
                c["missed"] += qty - 1
                scan_clean = False
            if pred is None:
                c["asked"] += 1              # system said "unsure", buyer picked
                scan_clean = total_ok = False
            elif pred == final:
                c["correct"] += 1
                guessed_total += prices.get(pred, 0)
            else:
                c["wrong"] += 1              # confident but wrong — the costly kind
                confusions[(pred, final)] += 1
                scan_clean = False
                guessed_total += prices.get(pred, 0)
            if qty > 1:
                total_ok = False             # the shown total counted only one piece
        for a in e.get("added", []):
            c["missed"] += 1                 # detector didn't find it, buyer added by hand
            final_total += prices.get(a, 0)
            scan_clean = False
        c["scan_clean"] += scan_clean
        c["scan_total_ok"] += total_ok and abs(guessed_total - final_total) < 0.005
    return {"counts": c, "confusions": confusions}


def main():
    """CLI entry: read the log (optionally from --since), summarise, print a table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", help="only entries on/after this date (YYYY-MM-DD)")
    ap.add_argument("--log", default=str(config.LOG_FILE))
    args = ap.parse_args()

    path = Path(args.log)
    if not path.exists():
        sys.exit(f"no log yet: {path}")
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            if not args.since or e.get("time", "") >= args.since:
                entries.append(e)
    catalog = load_catalog(config.CATALOG_CSV)
    r = summarize(entries, {p.id: p.price for p in catalog.values()})
    c = r["counts"]
    real_items = c["correct"] + c["wrong"] + c["asked"] + c["missed"]

    def pct(a, b):
        """Format a/b as a right-aligned percentage, or a dash when b is 0."""
        return f"{100 * a / b:5.1f}%" if b else "   - "

    print(f"scans: {c['scans']}   items actually bought: {real_items}\n")
    print(f"  auto-correct      {c['correct']:5}  {pct(c['correct'], real_items)}  system named it right")
    print(f"  wrong guess       {c['wrong']:5}  {pct(c['wrong'], real_items)}  confident but wrong (worst)")
    print(f"  asked buyer       {c['asked']:5}  {pct(c['asked'], real_items)}  marked unsure")
    print(f"  missed            {c['missed']:5}  {pct(c['missed'], real_items)}  not detected, added by hand")
    print(f"  false boxes       {c['false_box']:5}          deleted by buyer (background / duplicate)\n")
    print(f"  scans with nothing to fix:        {pct(c['scan_clean'], c['scans'])}")
    print(f"  scans where shown total was right: {pct(c['scan_total_ok'], c['scans'])}")
    if r["confusions"]:
        print("\nmost common mix-ups (guessed → actually):")
        for (p, f), n in r["confusions"].most_common(10):
            print(f"  {n:3}×  {catalog[p].name if p in catalog else p}  →  {catalog[f].name if f in catalog else f}")


if __name__ == "__main__":
    main()
