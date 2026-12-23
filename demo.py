"""Watch one document being read. Writes results/replay.html and, with --video, results/demo.mp4.

  python demo.py --seed 1003 --video                       a synthetic slip
  python demo.py --doc bill.png --fields "Invoice no,Total" your own document image
"""
import argparse
import base64
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from lookagain.benchmark import load_doc
from lookagain.brain import Episode
from lookagain.readers import PatramReader, TesseractReader
from lookagain.slips import FIELDS, H_MM, PX, W_MM, font, make_slip
from lookagain.world import World  # selects headless rendering, so it comes before mujoco
import mujoco

ROOT = Path(__file__).parent


def side_camera():
    c = mujoco.MjvCamera()
    c.lookat[:] = [.15, 0, .13]
    c.distance, c.azimuth, c.elevation = .82, 138, -27
    return c


def jpg(img, q=82):
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img[..., ::-1], [1, q])[1]).decode()


def wording(p, first):
    if first:
        return "First look at the whole page"
    c = p["reason"]
    return {"glare": "Glare hid some fields, so it picked an angle that avoids the lamp",
            "covered": "Something covers a field, so it checked from another side",
            "too small": "The print was too small, so it moved closer",
            "not found": "Some labels were not seen yet, so it searched the unseen area",
            "needs a second look": "Read once already, so it took a second photo to confirm"}.get(c, "Unclear, so it tried a different view")


def panel(ep, labels, shot, note, w=560, h=720):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    if shot is not None:
        k = min((w - 40) / shot.shape[1], 300 / shot.shape[0])
        s = cv2.resize(shot, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        im.paste(Image.fromarray(s), (20, 20))
    words, line, y = note.split(), "", 334
    for wd in words + [None]:
        if wd is None or d.textlength(line + " " + wd, font=font(19, True)) > w - 40:
            d.text((20, y), line, font=font(19, True), fill=(20, 24, 28)); y += 26; line = wd or ""
        else:
            line = (line + " " + wd).strip()
    y = 400
    for k in ep.keys:
        v = ep.final.get(k)
        col = (20, 24, 28) if v else ((190, 40, 30) if k in ep.given_up else (120, 126, 130))
        d.text((20, y), labels[k].title(), font=font(18), fill=col)
        d.text((280, y), v or ("Ask a person" if k in ep.given_up else "Not sure yet"), font=font(18, True), fill=col)
        d.line([20, y + 29, w - 20, y + 29], fill=(222, 224, 224)); y += 36
        if y > h - 50:
            break
    d.text((20, h - 24), "Simulation. Reader: " + ("Patram 1.5" if ep.reader.name.startswith("patram") else "Tesseract stand-in, not Patram"), font=font(14), fill=(90, 96, 100))
    return np.array(im)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--reader", choices=["patram", "tesseract"], default="patram")
    a.add_argument("--url", default="http://localhost:8000")
    a.add_argument("--seed", type=int, default=1003)
    a.add_argument("--doc"); a.add_argument("--fields")
    a.add_argument("--budget", type=int, default=6)
    a.add_argument("--video", action="store_true")
    a.add_argument("--eval", default="results/eval.json", help="evaluation to show under the replay, if it exists")
    o = a.parse_args()
    truth, lost, rot = None, set(), False
    if o.doc:
        if not o.fields:
            a.error("--doc needs --fields, for example --fields \"Invoice no,Total\"")
        tex, rot = load_doc(o.doc)
        fields = [(f.strip().lower().replace(" ", "_"), f.strip().upper(), None if o.reader == "patram" else r".+") for f in o.fields.split(",") if f.strip()]
    else:
        tex, truth, lost = make_slip(o.seed)
        fields = FIELDS
    labels = {f[0]: f[1] for f in fields}
    rd = PatramReader(o.url) if o.reader == "patram" else TesseractReader()
    w = World(o.seed, tex)
    ep = Episode(w, rd, fields, checks=not o.doc, budget=o.budget, seed=o.seed, rot=rot)
    cam, steps, ff = side_camera(), [], None
    (ROOT / "results").mkdir(exist_ok=True)
    if o.video:
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "20",
                               "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart", str(ROOT / "results/demo.mp4")], stdin=subprocess.PIPE)
    prev, before = w.q.copy(), panel(ep, labels, None, "Starting")
    while ep.step():
        p = ep.photos[-1]
        note = wording(p, len(ep.photos) == 1)
        if ff:
            now = w.q.copy()
            n = max(10, int(np.degrees(np.abs(now - prev).max()) / 60 * 20))
            for i in range(1, n + 1):
                t = i / n; t = t * t * (3 - 2 * t)
                w.set_joints(prev + (now - prev) * t)
                ff.stdin.write(np.hstack([w.shoot(cam, 720, 720, False)[0], before]).tobytes())
            w.set_joints(now)
            after = panel(ep, labels, p["image"], note)
            still = np.hstack([w.shoot(cam, 720, 720, False)[0], after]).tobytes()
            for _ in range(46):
                ff.stdin.write(still)
            prev, before = now, after
        k = min(1, 900 / p["image"].shape[1])
        steps.append(dict(note=note, tilt=round(p["tilt"]), dist=round(p["dist_mm"]), region=p["region"], reads=p["reads"], accepted=p["accepted"],
                          given_up=sorted(ep.given_up), photo=jpg(cv2.resize(p["image"], None, fx=k, fy=k, interpolation=cv2.INTER_AREA)),
                          arm=jpg(w.shoot(cam, 560, 420, False)[0])))
    if ff:
        ff.stdin.close(); ff.wait()
    res = ep.result()
    ev = ROOT / o.eval
    data = dict(reader=rd.name, labels=labels, steps=steps, result=res, seed=o.seed, truth=truth, lost=sorted(lost),
                eval=(lambda e: {k: e[k] for k in ("reader", "slips", "budget", "summary")})(json.loads(ev.read_text())) if ev.exists() else None)
    html = (ROOT / "assets/replay_template.html").read_text().replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/"))
    (ROOT / "results/replay.html").write_text(html)
    print(json.dumps(res, indent=1))
    if truth:
        print("wrong answers:", [k for k, v in res["values"].items() if v != truth[k]] or "none", " destroyed on paper:", sorted(lost) or "none")


if __name__ == "__main__":
    main()
