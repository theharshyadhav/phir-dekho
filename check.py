"""Check your own document with ordinary photos. No robot and no simulator: you are the arm.

  python check.py photo1.jpg photo2.jpg photo3.jpg --fields "Invoice no, Date, Total"
  python check.py slip*.jpg --fields "Gross weight, Tare weight, Net weight" --sum "Gross weight - Tare weight = Net weight"

Take 2 to 4 photos of the same page from clearly different angles, so glare falls in a different place each time.
Every field ends as accept, review or abstain, with a reason, and the tool says how to take the next photo.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from lookagain.readers import PatramReader, clean

TIPS = {"glare": "tilt the phone, or step to the side, so the bright patch moves away", "too small": "move closer", "covered": "move whatever is covering it",
        "not in view": "keep the whole page in the picture", "not found": "check that this field is on the page"}


def load(path, longest=1800):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((longest, longest))
    return np.array(im)


def same_shot(a, b):
    """A second copy of one photo proves nothing, so it must not count as a second look."""
    s = [np.asarray(Image.fromarray(x).convert("L").resize((48, 48)), float) for x in (a, b)]
    return abs(a.shape[0] / a.shape[1] - b.shape[0] / b.shape[1]) < .01 and np.abs(s[0] - s[1]).mean() < 1.5


def number(v):
    m = re.search(r"-?\d[\d,]*\.?\d*", str(v or "").replace(" ", ""))
    return float(m[0].replace(",", "")) if m else None


def parse_sum(text, labels):
    """'A - B = C' or 'A + B + C = D', with the field names used in --fields."""
    find = {clean(x): x for x in labels}
    left, right = text.split("=")
    parts = re.split(r"\s([+-])\s", " " + left.strip())
    terms = [(1 if i == 0 or parts[i - 1] == "+" else -1, parts[i].strip()) for i in range(0, len(parts), 2)]
    for _, t in terms + [(1, right.strip())]:
        if clean(t) not in find:
            raise SystemExit(f'--sum uses "{t}", which is not in --fields')
    return [(s, find[clean(t)]) for s, t in terms], find[clean(right)]


def holds(rule, values):
    n = {k: number(values.get(k)) for k in [t for _, t in rule[0]] + [rule[1]]}
    return None if None in n.values() else abs(sum(s * n[t] for s, t in rule[0]) - n[rule[1]]) < .011


def decide(reads, labels, rule=None, agree=2):
    """The robot's rules: photos must agree, or the document's own sums must prove the values.
    `reads` holds one {label: {value, why, said}} per photo."""
    votes, show, causes, proven = {k: Counter() for k in labels}, {}, {k: Counter() for k in labels}, {}
    for r in reads:
        for k in labels:
            a = r[k]
            if a["value"] is not None:
                votes[k][clean(a["value"])] += 1
                show.setdefault((k, clean(a["value"])), a["value"])
            else:
                causes[k][a.get("said") or "refused"] += 1
        if rule and holds(rule, {k: r[k]["value"] for k in labels}):
            proven.update({k: clean(r[k]["value"]) for k in [t for _, t in rule[0]] + [rule[1]]})
    out = {}
    for k in labels:
        v = votes[k]                                     # "12" next to "12/10/2026" is a cut or washed-out reading, not a second opinion
        top = Counter({x: n for x, n in v.items() if not any(x != y and (y.startswith(x) or y.endswith(x)) for y in v)}).most_common(2)
        val = show[(k, top[0][0])] if top else None
        if proven.get(k) and [x for x, _ in top] == [proven[k]]:
            out[k] = dict(status="accept", value=show[(k, proven[k])], reason="the sums prove it")
        elif top and top[0][1] >= agree and (len(top) == 1 or top[0][1] - top[1][1] >= 2):
            out[k] = dict(status="accept", value=val, reason=f"{top[0][1]} photos agree")
        elif len(top) > 1:
            out[k] = dict(status="review", value=val, reason="photos disagree: " + ", ".join(show[(k, v)] for v, _ in top), next_photo="take another photo from a new angle")
        elif top:
            out[k] = dict(status="review", value=val, reason="read in only one photo", next_photo="take another photo from a new angle")
        else:
            c = causes[k].most_common(1)[0][0] if causes[k] else "refused"
            out[k] = dict(status="abstain", value=None, reason=c, next_photo=TIPS.get(c, "take a clearer photo from a new angle"))
    if rule and holds(rule, {k: v["value"] for k, v in out.items() if v["status"] == "accept"}) is False:
        for k in [t for _, t in rule[0]] + [rule[1]]:
            out[k].update(status="review", reason="the sums do not match")
    return out


def check(images, labels, reader, rule=None):
    keep = []
    for im in images:
        if not any(same_shot(im, b) for b in keep):
            keep.append(im)
    fields = [(k, k, None) for k in labels]
    reads = [reader.read(im, fields, known=labels) for im in keep]      # no grid question: nothing has to be aimed
    return dict(photos_used=len(keep), copies_ignored=len(images) - len(keep), fields=decide(reads, labels, rule))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("photos", nargs="+"); a.add_argument("--fields", required=True, help='comma separated, as printed on the page')
    a.add_argument("--sum", help='optional arithmetic on the page, e.g. "Subtotal + Tax = Total"')
    a.add_argument("--url", default="http://localhost:8000"); a.add_argument("--out")
    o = a.parse_args()
    labels = [x.strip() for x in o.fields.split(",") if x.strip()]
    res = check([load(p) for p in o.photos], labels, PatramReader(o.url), parse_sum(o.sum, labels) if o.sum else None)
    text = json.dumps(res, indent=1, ensure_ascii=False); print(text)
    if o.out: Path(o.out).write_text(text)


if __name__ == "__main__":
    main()
