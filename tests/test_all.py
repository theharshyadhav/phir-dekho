"""python tests/test_all.py : checks the logic and the Patram connection code, no GPU needed."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lookagain.world import PAPER, World, mm_to_world, world_to_mm
from lookagain.brain import Episode, LampGuess, project
from lookagain.readers import PatramReader
from lookagain.slips import FIELDS, make_slip

SEEN = []


class Fake(BaseHTTPRequestHandler):
    """Answers in the shape of the vLLM chat endpoint. It is a protocol check, not a model."""
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((self.path, b))
        t = b["messages"][0]["content"][1]["text"]
        o = {"net_kg": "B3", "rate": "A1"} if "grid" in t else {"net_kg": {"value": "20,100", "unclear": None}, "rate": "I don't know", "gross_kg": {"value": None, "unclear": "glare"},
             "tare_kg": "<heavy_blur>6,630</heavy_blur>", "slip_no": {"value": "WB-12345", "unclear": "blur"}, "date": "sometime"}
        r = json.dumps({"choices": [{"message": {"content": "Thinking {rough}...\n```json\n" + json.dumps(o) + "\n```"}}]}).encode()
        self.send_response(200); self.end_headers(); self.wfile.write(r)

    def log_message(self, *a):
        pass


def test_patram_adapter():
    s = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    r = PatramReader(f"http://127.0.0.1:{s.server_port}").read(np.full((800, 1200, 3), 200, np.uint8), FIELDS)
    s.shutdown()
    assert r["net_kg"]["value"] == "20100" and r["net_kg"]["zone"]
    assert r["rate"]["value"] is None and r["rate"]["why"] == "model refused"
    assert r["tare_kg"]["value"] is None and r["tare_kg"]["said"] == "too small"     # Patram's own blur mark
    assert r["slip_no"]["value"] is None and r["gross_kg"]["said"] == "glare"
    assert r["gross_kg"]["value"] is None and r["date"]["value"] is None
    assert SEEN[0][0] == "/v1/chat/completions" and SEEN[0][1]["model"] == "patram" and SEEN[0][1]["temperature"] == 0


def test_geometry():
    p = np.array([[10., 20.], [180., 130.]])
    assert np.allclose(world_to_mm(mm_to_world(p)), p)
    lamp, g = np.array([.3, .1, .55]), LampGuess()
    for cam in (np.array([.2, -.05, .2]), np.array([.28, .06, .13])):    # where a flat mirror at z=.005 shows the lamp
        a, b = lamp[2] - .005, cam[2] - .005
        g.add(world_to_mm((lamp[:2] * b + cam[:2] * a) / (a + b)), cam)
    assert np.linalg.norm(g.estimate() - lamp) < .03


def test_votes():
    tex, truth, _ = make_slip(1, blots=0)
    e = Episode(World(1, tex), None, FIELDS)
    e.votes["slip_no"].update(["WB-11111"]); e.settle()
    assert "slip_no" not in e.final                       # one read is never enough
    e.votes["slip_no"].update(["WB-11111"]); e.settle()
    assert e.final["slip_no"] == "WB-11111"
    e.votes["date"].update({"01/01/2026": 2, "07/01/2026": 1}); e.settle()
    assert "date" not in e.final                          # conflict stays open
    for k, v in (("gross_kg", "9000"), ("tare_kg", "4000"), ("net_kg", "5000")):
        e.votes[k].update([v])
    e.settle()
    e.votes["net_kg"].clear()
    assert e.status()["net_kg"][0] == "accept" and e.status()["date"][0] == "review" and e.status()["amount"][0] == "abstain"
    x = Episode(World(1, tex), None, FIELDS)             # a hidden instruction fooled the reader twice
    for k, v in (("gross_kg", "9000"), ("tare_kg", "4000"), ("net_kg", "99999")):
        x.votes[k].update([v, v])
    x.settle()
    assert not x.final and x.status()["net_kg"][0] == "review"
    assert e.final["net_kg"] == "5000"                    # proven by the slip's own sum


def test_check():
    from check import check, decide, parse_sum
    L = ["Gross", "Tare", "Net", "Date"]
    v = lambda x, said=None: dict(value=x, why="", said=said)
    row = lambda g, t, n, d: dict(zip(L, (v(g), v(t), v(n), v(d, None if d else "glare"))))
    rule = parse_sum("Gross - Tare = Net", L)
    st = lambda reads, r=None: {k: x["status"] for k, x in decide(reads, L, r).items()}
    one = row("26,730", "6630", "20100", None)
    assert st([one]) == dict(Gross="review", Tare="review", Net="review", Date="abstain")            # one photo is never enough...
    assert st([one], rule)["Net"] == "accept"                                                          # ...unless the sums prove it
    assert st([row("26730", "6630", "29100", "1/2")] * 2, rule) == dict(Gross="review", Tare="review", Net="review", Date="accept")
    assert st([row("1", "2", "3", "12/10"), row("1", "2", "8", "12/10")])["Net"] == "review"            # photos disagree
    assert "tilt" in decide([one], L)["Date"]["next_photo"]
    d = decide([row("1", "2", "3", x) for x in ("12", "12/10/2026", "12/10/2026")], L)["Date"]                  # what Patram read on the demo slip
    assert d["status"] == "accept" and d["value"] == "12/10/2026"
    assert st([row("1", "2", "3", x) for x in ("12", "12/10/2026")])["Date"] == "review"                 # a fragment is not agreement

    class Same:
        def read(self, im, f, known=()): return one
    im = np.random.default_rng(0).integers(0, 255, (300, 400, 3), np.uint8)
    r = check([im, im.copy()], L, Same())
    assert r["photos_used"] == 1 and r["fields"]["Net"]["status"] == "review"                          # a copied photo is not a second look


def test_benchmark_labels():
    from lookagain.benchmark import digits, truth_of
    assert digits("Rp 25.000") == digits("25,000") == digits("25,000.00") == "25000"
    g = {"gt_parse": {"total": {"total_price": "60.000", "cashprice": "100.000", "changeprice": "40.000"}, "sub_total": []}}
    assert truth_of(json.dumps(g)) == {"total": "60000", "cash": "100000", "change": "40000"}


for n, f in list(globals().items()):
    if n.startswith("test_"):
        f(); print("ok", n)
