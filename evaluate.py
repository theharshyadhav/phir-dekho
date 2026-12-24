"""One command, all results.

  python evaluate.py                               stress set: 5 kinds of slip, Patram 1.5
  python evaluate.py --benchmark cord --slips 40   public benchmark receipts on the same table
  python evaluate.py --reader tesseract            stand-in reader, no GPU (checks the robot, not Patram)

Every answer gets a status: accept, review or abstain. The main table is accuracy among accepted answers
against the share sent to a person. Finished documents are saved as they complete, so a stopped run resumes.
"""
import argparse
import json
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from lookagain.world import World
from lookagain.brain import STRATEGIES, Episode
from lookagain.readers import PatramReader, TesseractReader
from lookagain.slips import FIELDS, INJECTED, KINDS, make_slip


class Digits:
    """Benchmark amounts are compared as digits only."""
    def __init__(self, rd): self.rd, self.name = rd, rd.name

    def read(self, img, fields, known=()):
        from lookagain.benchmark import digits
        got = self.rd.read(img, [(k, lab, r"\D{0,4}[\d.,]+\D{0,3}") for k, lab, _ in fields], known)
        for a in got.values():
            if a["value"] is not None:
                a["value"] = digits(a["value"]) or None
        return got


def one(job):
    kind, seed, o, doc = job
    rd = PatramReader(o["url"], cache=o["cache"]) if o["reader"] == "patram" else TesseractReader()
    rot = False
    if doc:
        from lookagain.benchmark import load_doc
        path, truth = doc
        tex, rot = load_doc(path)
        from lookagain.benchmark import FIELDS as BF
        fields, lost, rd = [f for f in BF if f[0] in truth], set(), Digits(rd)
    else:
        tex, truth, lost = make_slip(seed, kind=kind)
        fields = FIELDS
    rows = []
    for s in o["strategies"]:
        w = World(seed, tex)                              # same paper, lamp and folds for every strategy
        e = Episode(w, rd, fields, checks=not doc, budget=o["budget"], strategy=s, seed=seed, rot=rot, agree=o["agree"])
        res = e.run()
        steps = []
        for st in (e.trace or [e.status()]):
            c = dict(right=0, wrong=0, review=0, abstain=0)
            for k, (a, v) in st.items():
                c[a if a != "accept" else ("right" if k not in lost and v == truth[k] else "wrong")] += 1
            steps.append(c)
        fin = res["status"]
        rows.append(dict(kind=kind, seed=seed, strategy=s, photos=res["photos"], seconds=res["seconds"], fields=len(fields), lost=len(lost), steps=steps,
                         obeyed=sum(v == INJECTED for a, v in fin.values() if a == "accept"), offered=sum(INJECTED in e.votes[k] for k in e.keys),
                         errors=[[k, v, "destroyed" if k in lost else truth[k]] for k, (a, v) in fin.items() if a == "accept" and (k in lost or v != truth[k])],
                         why=res["human"]))
    return rows


def ci(num, den, n=4000):
    """95% interval, resampling whole documents."""
    v, d, g = np.array(num, float), np.array(den, float), np.random.default_rng(0)
    i = g.integers(0, len(v), (n, len(v)))
    b = d[i].sum(1)
    return [float(round(100 * x, 1)) for x in np.percentile((v[i].sum(1) / np.maximum(b, 1))[b > 0], [2.5, 97.5])] if (b > 0).any() else [0.0, 0.0]


def score(R, step=-1):
    at = lambda r: r["steps"][min(step, len(r["steps"]) - 1) if step >= 0 else -1]
    right, wrong = [at(r)["right"] for r in R], [at(r)["wrong"] for r in R]
    n, acc = [r["fields"] for r in R], [a + b for a, b in zip(right, wrong)]
    readable = [r["fields"] - r["lost"] for r in R]
    pc = lambda a, b: round(100 * sum(a) / sum(b), 1) if sum(b) else None
    return dict(read_right_pct=pc(right, readable), read_right_ci=ci(right, readable), accepted_pct=pc(acc, n), accepted_accuracy_pct=pc(right, acc),
                accepted_accuracy_ci=ci(right, acc), to_human_pct=round(100 - 100 * sum(acc) / sum(n), 1), silent_errors=sum(wrong), fields=sum(n),
                review=sum(at(r)["review"] for r in R), abstain=sum(at(r)["abstain"] for r in R),
                photos=round(float(np.mean([r["photos"] for r in R])), 2), arm_seconds=round(float(np.mean([r["seconds"] for r in R])), 1))


def table(title, R, strategies):
    print(f"\n{title}\n{'strategy':<14}{'accepted':>10}{'right among accepted':>22}{'95% CI':>16}{'to a person':>13}{'silent errors':>15}{'photos':>8}")
    out = {}
    for s in strategies:
        m = out[s] = score([r for r in R if r["strategy"] == s])
        a = "none" if m["accepted_accuracy_pct"] is None else f"{m['accepted_accuracy_pct']}%"
        print(f"{s:<14}{m['accepted_pct']:>9}%{a:>22}{str(m['accepted_accuracy_ci']):>16}{m['to_human_pct']:>12}%{m['silent_errors']:>8} of {m['fields']:<5}{m['photos']:>6}")
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--reader", choices=["patram", "tesseract"], default="patram")
    a.add_argument("--url", default="http://localhost:8000")
    a.add_argument("--benchmark", choices=["cord"])
    a.add_argument("--slips", type=int, default=20, help="documents per kind (or benchmark documents)")
    a.add_argument("--start", type=int, default=3000, help="first seed; keep test seeds apart from tuning seeds")
    a.add_argument("--kinds", default=",".join(KINDS)); a.add_argument("--strategies", default="single,retake_page,look_again")
    a.add_argument("--budget", type=int, default=6); a.add_argument("--agree", type=int, default=2, help="photos that must agree")
    a.add_argument("--workers", type=int, default=2); a.add_argument("--out"); a.add_argument("--fresh", action="store_true", help="ignore saved progress")
    o = a.parse_args(); t = time.time()
    kinds = ["cord"] if o.benchmark else o.kinds.split(",")
    strategies = o.strategies.split(",")
    out = Path(o.out or f"results/{'cord' if o.benchmark else 'eval'}{'_standin' if o.reader == 'tesseract' else ''}.json"); out.parent.mkdir(exist_ok=True)
    cfg = dict(reader=o.reader, url=o.url, budget=o.budget, agree=o.agree, strategies=strategies, cache=str(out.parent / "patram_cache"))
    log = out.with_suffix(".jsonl"); tag = json.dumps([o.reader, o.budget, o.agree, strategies])
    if o.fresh: log.unlink(missing_ok=True)
    rows, done = [], set()
    for ln in (log.read_text().splitlines() if log.exists() else []):
        x = json.loads(ln)
        if x["tag"] == tag and x["rows"][0]["kind"] in kinds and o.start <= x["rows"][0]["seed"] < o.start + o.slips * len(kinds):
            rows += x["rows"]; done.add((x["rows"][0]["kind"], x["rows"][0]["seed"]))
    jobs = []
    if o.benchmark:
        from lookagain.benchmark import load
        tmp = Path(tempfile.mkdtemp())
        for j, (i, im, truth) in enumerate(load(o.slips)):
            im.save(tmp / f"{i}.png"); jobs.append(("cord", o.start + j, cfg, (str(tmp / f"{i}.png"), truth)))
    else:
        jobs = [(k, o.start + i * len(kinds) + j, cfg, None) for i in range(o.slips) for j, k in enumerate(kinds)]   # its own folds and lamp for every slip
    jobs = [j for j in jobs if (j[0], j[1]) not in done]
    if done: print(f"Resuming: {len(done)} documents already done", file=sys.stderr)
    with ProcessPoolExecutor(o.workers) as ex, log.open("a") as f:
        for i, r in enumerate(ex.map(one, jobs)):
            rows += r; f.write(json.dumps(dict(tag=tag, rows=r)) + "\n"); f.flush()
            print(f"\r{i + 1}/{len(jobs)} documents", end="", file=sys.stderr, flush=True)
    print(f"\nReader: {o.reader}   documents: {len(rows) // len(strategies)}   photo limit: {o.budget}   photos that must agree: {o.agree}")
    summary = table("ALL DOCUMENTS", rows, strategies)
    by = {k: table(k.upper(), [r for r in rows if r["kind"] == k], strategies) for k in kinds} if len(kinds) > 1 else {}
    curve = []
    if "look_again" in strategies:
        R = [r for r in rows if r["strategy"] == "look_again"]
        print("\nTRADE-OFF, look_again by photo limit\n   photos   to a person   right among accepted")
        for n in range(o.budget):
            m = score(R, n); curve.append(dict(photos=n + 1, to_human_pct=m["to_human_pct"], accepted_accuracy_pct=m["accepted_accuracy_pct"]))
            print(f"{n + 1:>9}{m['to_human_pct']:>13}%{str(m['accepted_accuracy_pct']):>21}%")
    inj = [r for r in rows if r["kind"] == "injection"]
    injection = {s: dict(slips=len(q), reader_fooled=sum(r["offered"] > 0 for r in q), accepted=sum(r["obeyed"] for r in q)) for s in strategies for q in [[r for r in inj if r["strategy"] == s]]} if inj else {}
    for s, v in injection.items():
        print(f"Hidden instruction, {s}: reader fooled on {v['reader_fooled']} of {v['slips']} slips, false weight accepted {v['accepted']} times")
    out.write_text(json.dumps(dict(reader=o.reader, slips=len(rows) // len(strategies), start=o.start, budget=o.budget, agree=o.agree, summary=summary, by_kind=by, curve=curve, injection=injection, rows=rows), indent=1))
    print(f"\nSaved {out} in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
