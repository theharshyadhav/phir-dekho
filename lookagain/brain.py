"""The look-again loop: read, find out why a field was refused, move to fix that cause, vote, or give up.

The controller sees only photos, the reader's answers and the arm's own (noisy) joint angles.
It never sees the lamp position, the paper's shape or the true values.
"""
from collections import Counter
from itertools import product

import cv2
import numpy as np

from .readers import PPM
from .world import CH, CW, FOVY, PAPER, mm_to_world, world_to_mm

F = CH / 2 / np.tan(np.radians(FOVY) / 2)
PLANE = 0.005                                          # assumed paper height
OVERVIEW = .185
STRATEGIES = ("single", "retake_page", "random_angle", "look_again")


def project(pose, mm):
    pos, mat = pose
    xy = mm_to_world(mm)
    c = (np.concatenate([xy, np.full(xy.shape[:-1] + (1,), PLANE)], -1) - pos) @ mat
    return np.stack([CW / 2 + F * c[..., 0] / -c[..., 2], CH / 2 - F * c[..., 1] / -c[..., 2]], -1)


def rectify(img, pose, centre):
    """Upright, true-scale crop around `centre` (mm) holding only pixels the camera really saw."""
    def rect(s):
        return (max(0, centre[0] - 100 * s), max(0, centre[1] - 70 * s), min(200, centre[0] + 100 * s), min(140, centre[1] + 70 * s))

    def seen(r):
        p = project(pose, np.array([[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]], float))
        return (p > 4).all() and (p[:, 0] < CW - 4).all() and (p[:, 1] < CH - 4).all()

    s = next((s for s in np.arange(2.0, .15, -.04) if seen(rect(s))), .2)
    r = list(rect(s))
    for step in (8, 2):                                  # then push every side out on its own as far as the photo allows
        grown = True
        while grown:
            grown = False
            for i, d in enumerate((-step, -step, step, step)):
                q = list(r)
                q[i] = min((200, 140, 200, 140)[i], max(0, q[i] + d))
                if q[i] != r[i] and seen(q):
                    r, grown = q, True
    src = np.array([[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]], float)
    dst = np.array([[0, 0], [r[2] - r[0], 0], [r[2] - r[0], r[3] - r[1]], [0, r[3] - r[1]]]) * PPM
    H = cv2.getPerspectiveTransform(project(pose, src).astype(np.float32), dst.astype(np.float32))
    return cv2.warpPerspective(img, H, (int((r[2] - r[0]) * PPM), int((r[3] - r[1]) * PPM)), flags=cv2.INTER_CUBIC), r


class LampGuess:
    """A bright patch is a mirror: camera, patch and paper normal give a ray towards the lamp.
    Two patches from different views triangulate it."""
    def __init__(self):
        self.rays = []

    def add(self, spot_mm, cam):
        p = np.r_[mm_to_world(spot_mm), PLANE]
        d = p - cam
        self.rays.append((p, np.array([d[0], d[1], -d[2]]) / np.linalg.norm(d)))

    def estimate(self):
        if not self.rays:
            return None
        single = np.mean([p + r * (.55 / r[2]) for p, r in self.rays], 0)
        A, b = 4e-1 * np.eye(3), 4e-1 * single          # pulled to the one-ray guess when rays are parallel
        for p, r in self.rays:
            M = np.eye(3) - np.outer(r, r)
            A, b = A + M, b + M @ p
        return np.linalg.solve(A, b)


def glare_mask(rect):
    g = cv2.GaussianBlur(cv2.cvtColor(rect, cv2.COLOR_RGB2GRAY), (0, 0), 3)
    return g > 236


def diagnose(rect, box, pxmm):
    """Why can't this patch be read?"""
    x0, y0, x1, y1 = [int(max(0, v) * PPM) for v in box]
    p = rect[y0:y1, x0:x1]
    if p.size == 0:
        return "not in view"
    if glare_mask(rect)[y0:y1, x0:x1].mean() > .05:
        return "glare"
    dark = (cv2.cvtColor(p, cv2.COLOR_RGB2GRAY) < 80).astype(np.uint8)
    if cv2.erode(dark, np.ones((13, 13), np.uint8)).any():
        return "covered"
    return "too small" if pxmm < 6 else "unclear"


class Episode:
    def __init__(self, world, reader, fields, checks=True, budget=6, strategy="look_again", seed=0, rot=False, agree=2):
        self.w, self.reader, self.fields = world, reader, fields
        self.keys = [f[0] for f in fields]
        self.checks, self.budget, self.strategy, self.rot = checks, budget, strategy, rot
        self.agree, self.trace, self.patience = agree, [], 5
        self.rng = np.random.default_rng(seed)
        self.votes = {k: Counter() for k in self.keys}
        self.zone, self.cause = {}, {}
        self.covered = Counter()
        self.clean = np.zeros((14, 20), bool)            # 10 mm page cells already seen without glare
        self.final, self.given_up = {}, {}
        self.refused, self.views = Counter(), {k: [] for k in self.keys}
        self.lamp, self.photos, self.seconds = LampGuess(), [], 0.0

    # --- acting ---
    def view(self, target_mm, az, tilt, dist):
        t = np.r_[mm_to_world(target_mm), PLANE]
        return t + dist * np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)]), t

    def go(self, options):
        for target, az, tilt, dist in options:
            pos, t = self.view(target, az, tilt, dist)
            q = self.w.solve(pos, t)
            if q is not None:
                self.seconds += float(np.degrees(np.abs(q - self.w.q).max())) / 60 + .5   # 60 deg/s, half a second to settle
                self.w.set_joints(q)
                return np.asarray(target, float), (np.degrees(tilt), dist, az)
        return None

    def overview(self):
        return [((100, 70), np.pi, t, d) for t, d in product((.05, .15, .25), (OVERVIEW, OVERVIEW - .015, OVERVIEW - .03))]

    def snap(self, target, info, reason):
        img, pose = self.w.shoot()
        rect, r = rectify(img, pose, target)
        ask = [f for f in self.fields if f[0] not in self.final and f[0] not in self.given_up]
        got = self._read(rect, ask) if ask else {}
        dist = np.linalg.norm(pose[0] - np.r_[mm_to_world(target), PLANE])
        pxmm = F / dist / 1000
        m = glare_mask(rect)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        if n > 1:
            i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            if st[i, cv2.CC_STAT_AREA] > 40 * PPM * PPM:
                self.lamp.add(cen[i] / PPM + np.array(r[:2]), pose[0])
        g = cv2.resize(m.astype(np.float32), None, fx=.1 / PPM, fy=.1 / PPM, interpolation=cv2.INTER_AREA)
        i0, j0 = int(round(r[1] / 10)), int(round(r[0] / 10))
        g = g[:14 - i0, :20 - j0]
        self.clean[i0:i0 + g.shape[0], j0:j0 + g.shape[1]] |= g < .05
        log = dict(n=len(self.photos) + 1, reason=reason, target=[float(v) for v in target], tilt=float(info[0]),
                   dist_mm=float(info[1] * 1000), az=float(info[2]), region=[float(v) for v in r], reads={}, image=rect, q=self.w.q.copy())
        for k, a in got.items():
            if a["zone"]:
                z = np.array(a["zone"]) + np.array([r[0], r[1], r[0], r[1]])
                self.zone[k] = tuple(np.clip(z, 0, [200, 140, 200, 140]))
            self.remember(k, m, r, pose[0])
            c = ""
            if a["value"] is None:
                self.refused[k] += 1
            if a["value"] is not None:
                self.votes[k][a["value"]] += 1
            elif k in self.zone:
                z = self.zone[k]
                c = diagnose(rect, (z[0] - r[0], z[1] - r[1], z[2] - r[0], z[3] - r[1]), pxmm)
                if c == "covered":
                    self.covered[k] += 1
            else:
                c = a.get("said") or ("glare" if m.mean() > .02 else "not found")
            if c == "unclear" and a.get("said"):          # the photo shows nothing wrong: trust the model's own reason
                c = a["said"]
            if c in ("unclear", "not found", "not in view") and k in self.zone and getattr(self.reader, "relocate", False):
                self.zone.pop(k)                          # a clear photo of the wrong place: forget it and search again
            self.cause[k] = c
            log["reads"][k] = dict(value=a["value"], cause=c, why=a["why"])
        log["glare_mask_share"] = float(m.mean())
        self.photos.append(log)
        self.settle()
        log["accepted"] = dict(self.final)
        self.trace.append(self.status())

    def _read(self, rect, ask):
        if not self.rot:
            return self.reader.read(rect, ask, set(self.zone))
        w = rect.shape[1] / PPM                          # page lies sideways on the table: turn it upright to read
        got = self.reader.read(cv2.rotate(rect, cv2.ROTATE_90_COUNTERCLOCKWISE), ask, set(self.zone))
        for a in got.values():
            if a["zone"]:
                x0, y0, x1, y1 = a["zone"]
                a["zone"] = (w - y1, x0, w - y0, x1)
        return got

    # --- deciding ---
    def settle(self):
        if self.strategy == "single":                    # what you get today: believe every answer given
            self.final = {k: v.most_common(1)[0][0] for k, v in self.votes.items() if v}
            return
        for k in self.keys:
            if k in self.final or k in self.given_up:
                continue
            v = self.votes[k]
            whole = Counter({a: n for a, n in v.items() if not any(a != b and (b.startswith(a) or b.endswith(a)) for b in v)})
            top = whole.most_common(2)                   # "9936" next to "19936" is a cut or washed-out reading
            if top and top[0][1] >= self.agree and (len(top) == 1 or top[0][1] - top[1][1] >= 2):
                self.final[k] = top[0][0]
            elif self.strategy == "look_again" and self.covered[k] >= 2 and not top:
                self.given_up[k] = "covered in two views"
            elif self.strategy == "look_again" and self.refused[k] >= self.patience and not top:
                self.given_up[k] = f"unreadable in {self.patience} photos"
        if self.checks:
            self._arithmetic()
            self._contradiction()

    def _arithmetic(self):
        """Independent proof from the slip's own sums: gross - tare = net, net x rate = amount."""
        opt = lambda k: [self.final[k]] if k in self.final else list(self.votes[k])
        for g, t, n in product(opt("gross_kg"), opt("tare_kg"), opt("net_kg")):
            if int(g) - int(t) == int(n) > 0:
                for k, v in zip(("gross_kg", "tare_kg", "net_kg"), (g, t, n)):
                    self.final.setdefault(k, v)
        for n, r, a in product(opt("net_kg"), opt("rate"), opt("amount")):
            if int(n) * int(r) // 1000 == int(a) > 0:
                for k, v in zip(("net_kg", "rate", "amount"), (n, r, a)):
                    self.final.setdefault(k, v)

    def _contradiction(self):
        """Values that agree with each other in two photos can still be wrong together, for example when a hidden
        instruction changed one of them. If the slip's own sum fails, nobody in that sum is accepted."""
        f = self.final
        for ks, ok in ((("gross_kg", "tare_kg", "net_kg"), lambda g, t, n: g - t == n),
                       (("net_kg", "rate", "amount"), lambda n, r, a: n * r // 1000 == a)):
            if all(k in f for k in ks) and not ok(*(int(f[k]) for k in ks)):
                for k in ks:
                    self.given_up[k] = "the slip's sums disagree"
        for k in self.given_up:
            f.pop(k, None)

    def status(self):
        """Every field ends as accept, review (a person checks our best reading) or abstain (nothing readable)."""
        out = {}
        for k in self.keys:
            if k in self.final:
                out[k] = ("accept", self.final[k])
            elif self.votes[k]:
                out[k] = ("review", self.votes[k].most_common(1)[0][0])
            else:
                out[k] = ("abstain", None)
        return out

    def open(self):
        return [k for k in self.keys if k not in self.final and k not in self.given_up]

    def glare_risk(self, cam, mm):
        """0..1 score that the lamp reflects into the camera from these page points."""
        mm = np.asarray(mm, float)
        lamp = self.lamp.estimate()
        if lamp is None:
            return np.zeros(mm.shape[:-1])
        xy = mm_to_world(mm)
        p = np.concatenate([xy, np.full(xy.shape[:-1] + (1,), PLANE)], -1)
        u = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
        off = np.degrees(np.arccos(np.clip(u(u(lamp - p) + u(cam - p))[..., 2], -1, 1)))
        return 1 / (1 + np.exp((off - 13) / 2.5))

    def remember(self, k, mask, r, cam):
        """Was this field's spot washed out from this direction? Creases make glare local, so this beats any lamp model."""
        if k not in self.zone:
            return
        z = self.zone[k]
        x0, x1 = max(z[0] + 30, r[0]), min(z[2], r[2])
        y0, y1 = max(z[1] + 4, r[1]), min(z[3] - 4, r[3])
        if x1 - x0 < 8 or y1 - y0 < 3:
            return
        a = mask[int((y0 - r[1]) * PPM):int((y1 - r[1]) * PPM), int((x0 - r[0]) * PPM):int((x1 - r[0]) * PPM)]
        d = cam - np.r_[mm_to_world(((x0 + x1) / 2, (y0 + y1) / 2)), PLANE]
        self.views[k].append((d / np.linalg.norm(d), float(a.mean())))

    def spot_risk(self, k, cam):
        """Chance that field k is washed out from cam: the lamp model, corrected by what was seen from nearby directions."""
        z = self.zone[k]
        y = (z[1] + z[3]) / 2
        pts = np.array([[z[0] + 40, y], [z[2] - 12, y]])
        risk = float(self.glare_risk(cam, pts).max())
        d = cam - np.r_[mm_to_world(pts.mean(0)), PLANE]
        d /= np.linalg.norm(d)
        w = tot = 0.0
        for e, g in self.views[k]:
            near = np.exp(-(np.degrees(np.arccos(np.clip(d @ e, -1, 1))) / 12) ** 2)
            w += near
            tot += near * min(1.0, g * 4)
        return (risk * .5 + tot) / (.5 + w)

    def plan(self):
        """Score every candidate view by how many open fields it should make readable. Full-page views come first,
        because one of them can settle every field; close-ups are for print that stays unreadable."""
        todo = self.open()
        located = [k for k in todo if k in self.zone]
        lost = len(todo) - len(located)
        weight = {k: 1 / (1 + max(0, self.refused[k] - 1)) for k in todo}
        page = list(product(((100, 70), (88, 70), (112, 70)), np.arange(8) * np.pi / 4, (.08, .2, .32), (.165, .185)))
        near = [((min(150, max(50, (z[0] + z[2]) / 2)), (z[1] + z[3]) / 2), az, t, d) for k in located if self.refused[k] >= 2 and not self.votes[k]
                for z in [self.zone[k]] for az, t, d in product(np.arange(8) * np.pi / 4, (.15, .35), (.12, .14))]
        cells = (np.stack(np.meshgrid(np.arange(20), np.arange(14)), -1) + .5) * 10
        out = []
        for c, az, tilt, dist in page + near:
            c = np.array(c, float)
            cam, _ = self.view(c, az, tilt, dist)
            half = np.array([.64, .47]) * dist * 1000 * np.cos(tilt)
            gain = 0.0
            for k in located:
                z = self.zone[k]
                if abs(z[0] + 40 - c[0]) < half[0] and abs(z[2] - 8 - c[0]) < half[0] and abs((z[1] + z[3]) / 2 - c[1]) < half[1]:
                    gain += weight[k] * (1 - self.spot_risk(k, cam))
            if lost:
                f = (np.abs(cells - c) < half).all(-1)
                gain += sum(weight[k] for k in todo if k not in self.zone) * (1 - self.glare_risk(cam, cells[f])).sum() / cells[..., 0].size
            gain -= .15 * tilt
            for p in self.photos:                        # two photos from one place are not two opinions
                d = np.degrees(np.arccos(np.clip(np.dot(*(np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)]) for t, a in ((tilt, az), (np.radians(p["tilt"]), p["az"])))), -1, 1)))
                if d < 8 and np.linalg.norm(c - np.array(p["target"])) < 25:
                    gain -= .5
            out.append((gain + 1e-3 * self.rng.random(), tuple(c), az, tilt, dist))
        out.sort(key=lambda o: -o[0])
        causes = Counter(self.cause.get(k) or "needs a second look" for k in todo)
        return [o[1:] for o in out[:200]], causes.most_common(1)[0][0]

    def random_options(self):
        r, todo = self.rng, self.open()
        if self.strategy == "retake_page":
            return [((100, 70), r.uniform(-np.pi, np.pi), r.uniform(0, .4), r.uniform(.155, OVERVIEW)) for _ in range(60)]
        out = []
        for _ in range(60):
            k = todo[r.integers(len(todo))]
            z = self.zone.get(k)
            c = ((z[0] + z[2]) / 2, (z[1] + z[3]) / 2) if z else (r.uniform(45, 155), r.uniform(35, 105))
            out.append((c, r.uniform(-np.pi, np.pi), r.uniform(.05, .5), r.uniform(.115, .14)))
        return out

    def step(self):
        """One photo. Returns False when finished."""
        if not self.photos:
            opts, why = self.overview(), "first look at the whole page"
        elif self.strategy == "single" or len(self.photos) >= self.budget or not self.open():
            return False
        elif self.strategy == "look_again":
            opts, why = self.plan()
        else:
            opts, why = self.random_options(), "blind retake"
        got = self.go(opts)
        if got is None:
            return False
        self.snap(got[0], got[1], why)
        return True

    def run(self):
        while self.step():
            pass
        return self.result()

    def result(self):
        human = {k: self.given_up.get(k) or ("conflicting reads" if len(self.votes[k]) > 1 else
                 "seen once, not confirmed" if self.votes[k] else self.cause.get(k) or "refused") for k in self.keys if k not in self.final}
        return dict(values=dict(self.final), status=self.status(), human=human, photos=len(self.photos), seconds=round(self.seconds, 1))
