"""Score real photos: one folder per document, with photos named 1.jpg, 2.jpg, 3.jpg and a truth.json.

  python real_test.py real/            truth.json: {"fields": {"DATE": "12/10/2026", ...}, "sum": "A - B = C"}

Compares believing the first photo with checking all of them. Prints the same measures as evaluate.py.
"""
import argparse
import json
from pathlib import Path

from check import check, load, parse_sum
from lookagain.readers import PatramReader, clean

a = argparse.ArgumentParser(); a.add_argument("folder"); a.add_argument("--url", default="http://localhost:8000"); a.add_argument("--out", default="results/real.json")
o = a.parse_args()
rd, rows = PatramReader(o.url, cache="results/patram_cache"), []
for d in sorted(p for p in Path(o.folder).iterdir() if (p / "truth.json").exists()):
    t = json.loads((d / "truth.json").read_text()); truth, labels = t["fields"], list(t["fields"])
    photos = [load(p) for p in sorted(d.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    first = rd.read(photos[0], [(k, k, None) for k in labels], known=labels)
    res = check(photos, labels, rd, parse_sum(t["sum"], labels) if t.get("sum") else None)
    ok = lambda k, v: v is not None and clean(v) == clean(truth[k])
    rows.append(dict(document=d.name, photos=res["photos_used"], fields=len(labels),
                     single=dict(accepted=sum(first[k]["value"] is not None for k in labels), wrong=[[k, first[k]["value"], truth[k]] for k in labels if first[k]["value"] is not None and not ok(k, first[k]["value"])]),
                     look_again=dict(accepted=sum(v["status"] == "accept" for v in res["fields"].values()), wrong=[[k, v["value"], truth[k]] for k, v in res["fields"].items() if v["status"] == "accept" and not ok(k, v["value"])]),
                     detail=res["fields"]))
n = sum(r["fields"] for r in rows)
print(f"{len(rows)} real documents, {n} fields\n{'':<14}{'accepted':>10}{'wrong accepted':>16}")
for s in ("single", "look_again"):
    print(f"{s:<14}{100 * sum(r[s]['accepted'] for r in rows) / max(n, 1):>9.1f}%{sum(len(r[s]['wrong']) for r in rows):>16}")
Path(o.out).parent.mkdir(exist_ok=True); Path(o.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False))
