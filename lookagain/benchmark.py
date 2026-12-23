"""Public benchmark: CORD v2 receipts (test split), laid on the robot's table.

CORD (naver-clova-ix/cord-v2 on Hugging Face, CC BY 4.0) is real receipts with labelled fields. Only the test
split is read, only for scoring. Needs `pip install datasets` and internet access.
"""
import json
import re

import cv2
import numpy as np

from .slips import H_MM, PX, W_MM

FIELDS = [("total", "TOTAL", r"\d+"), ("cash", "CASH", r"\d+"), ("change", "CHANGE", r"\d+"), ("subtotal", "SUBTOTAL", r"\d+")]
SOURCE = {"total": ("total", "total_price"), "cash": ("total", "cashprice"), "change": ("total", "changeprice"),
          "subtotal": ("sub_total", "subtotal_price")}


def digits(v):
    """25.000 and 25,000 are the same amount on these receipts; a trailing .00 is dropped."""
    v = re.sub(r"[.,]00$", "", str(v).strip())
    return re.sub(r"\D", "", v)


def truth_of(label):
    gt = json.loads(label)["gt_parse"] if isinstance(label, str) else label["gt_parse"]
    out = {}
    for k, (a, b) in SOURCE.items():
        part = gt.get(a)
        v = part.get(b) if isinstance(part, dict) else None
        if isinstance(v, str) and digits(v):
            out[k] = digits(v)
    return out


def load(n, split="test"):
    from datasets import load_dataset
    out = []
    for i, x in enumerate(load_dataset("naver-clova-ix/cord-v2", split=split)):
        t = truth_of(x["ground_truth"])
        if len(t) >= 2:                                   # enough labelled fields to be worth a run
            out.append((i, x["image"].convert("RGB"), t))
        if len(out) == n:
            break
    return out


def load_doc(path):
    """Fit any image on the 200 x 140 mm sheet. Upright pages are laid sideways and turned back before reading."""
    im = cv2.imread(path)
    if im is None:
        raise SystemExit(f"Cannot read {path}. Give a PNG or JPG (export one PDF page first).")
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    rot = im.shape[0] > im.shape[1]
    if rot:
        im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
    W, H = W_MM * PX, H_MM * PX
    k = min(W / im.shape[1], H / im.shape[0])
    im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)[:H, :W]
    page = np.full((H, W, 3), 245, np.uint8)
    y, x = (H - im.shape[0]) // 2, (W - im.shape[1]) // 2
    page[y:y + im.shape[0], x:x + im.shape[1]] = im
    return page, rot
