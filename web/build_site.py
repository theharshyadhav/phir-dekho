"""Builds the project page in site/. The robot code runs for real; Patram's answers come from web/patram_demo.json.

  python get_assets.py && python web/build_site.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import cv2
import numpy as np

from lookagain.brain import Episode
from lookagain.slips import FIELDS, make_slip
from lookagain.world import World  # selects headless rendering, so it comes before mujoco
import mujoco

SKY = np.array([230, 242, 253])
CAPTIONS = [
    ("Look at the whole page", "Patram reads six of the eight fields. Gross minus tare equals net, so the three weights are proven and accepted."),
    ("Tilt away from the lamp", "The slip number, vehicle and amount match the first photo, so they are accepted. The date can be read for the first time."),
    ("Check the date again", "The date matches the second photo, so it is accepted. Only the rate is left."),
    ("Look at the stain from another side", "The rate is still covered by ink."),
    ("Try once more, then stop", "The ink really does hide the rate. The robot does not guess. It sends this field to a person."),
]


class Recorded:
    name, relocate = "patram-1.5", False

    def __init__(s):
        s.log, s.i = json.loads((HERE / "patram_demo.json").read_text()), 0

    def read(s, img, fields, known=()):
        a = s.log["photos"][s.i]; s.i += 1
        why = s.log["why"]
        return {k: dict(value=a[k], why="" if a[k] else "model refused", said=None if a[k] else why.get(k), zone=None) for k, _, _ in fields}


def view(w, cam, W, H):
    img = w.shoot(cam, W, H, False)[0]
    sky = (w._render(cam, W, H)[1] > 5).astype(np.float32)                 # nothing there: use the page's own light blue
    a = cv2.GaussianBlur(sky, (0, 0), .8)[..., None]
    return (img * (1 - a) + SKY * a).astype(np.uint8)


def camera(shift, dist):
    c = mujoco.MjvCamera()
    r = np.radians(138)
    c.lookat[:] = np.array([.15, 0, .15]) - np.array([np.sin(r), -np.cos(r), 0]) * shift
    c.distance, c.azimuth, c.elevation = dist, 138, -24
    return c


def main():
    out = HERE.parent / "site"; out.mkdir(exist_ok=True)
    save = lambda n, im, q=88: cv2.imwrite(str(out / n), im[..., ::-1], [1, q])
    tex, truth, lost = make_slip(3)
    w = World(3, tex)
    ep = Episode(w, Recorded(), FIELDS, seed=3)
    m = w.m
    m.vis.global_.offwidth, m.vis.global_.offheight = 1920, 1080
    look = [m.mat_rgba.copy(), m.geom_rgba.copy()]
    light = [np.array([[.98, .60, .12, 1] if c[0] > .5 else [.10, .16, .38, 1] for c in look[0]]), look[1].copy()]
    light[1][0], light[1][3] = [.80, .89, .97, 1], [.09, .15, .38, 1]       # table and stand
    amb = m.vis.headlight.ambient.copy()

    def paint(on):                                                          # page colours only for the side views, never for the robot's photos
        m.mat_rgba[:], m.geom_rgba[:] = light if on else look
        m.vis.headlight.ambient[:] = .5 if on else amb

    steps, seen = [], {}
    while ep.step():
        p = ep.photos[-1]; n = len(steps) + 1
        for k, r in p["reads"].items():
            if r["value"]:
                seen[k] = r["value"]
        im = p["image"]
        save(f"photo{n}.jpg", cv2.resize(im, None, fx=1100 / im.shape[1], fy=1100 / im.shape[1], interpolation=cv2.INTER_AREA))
        paint(True)
        save(f"arm{n}.jpg", view(w, camera(0, .80), 880, 660))
        if n == 2:
            save("robot.jpg", view(w, camera(.24, .80), 1920, 1080), 90)
        paint(False)
        steps.append(dict(title=CAPTIONS[n - 1][0], text=CAPTIONS[n - 1][1], ok=dict(p["accepted"]), once={k: v for k, v in seen.items() if k not in p["accepted"]}))
    res = ep.result()
    assert res["photos"] == len(CAPTIONS) and list(res["human"]) == ["rate"], res
    assert all(v == truth[k] for k, v in res["values"].items())
    data = dict(labels={f[0]: f[1].capitalize() for f in FIELDS}, steps=steps)
    html = (HERE / "page.html").read_text().replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/"))
    (out / "index.html").write_text(html)
    print("site/index.html,", len(steps), "photos")


if __name__ == "__main__":
    main()
