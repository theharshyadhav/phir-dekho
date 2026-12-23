"""MuJoCo workcell: SO-101 arm, wrist camera, crumpled glossy paper, one lamp.

MuJoCo gives geometry, robot kinematics and occlusion. The paper's optics (gloss,
shading, defocus, sensor noise) are computed per pixel from that geometry, because
MuJoCo's default renderer does not let a highlight wash out a texture.
"""
import os
from pathlib import Path
import sys
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PAPER = np.array([0.245, 0.0])          # paper centre on the table, metres
HALF = np.array([0.070, 0.100])         # half height (x), half width (y)
Z0, ZMAX = 0.002, 0.010
RISER = 0.10
NR, NC = 71, 101
CW, CH, FOVY = 1280, 960, 55.0
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
HOME = np.array([0, -1.2, 1.2, 0.9, 0.0])


def mm_to_world(mm):
    """Page millimetres (x right, y down) to table x, y. Page top faces away from the robot."""
    mm = np.asarray(mm, float)
    return np.stack([PAPER[0] + HALF[0] - mm[..., 1] / 1000,
                     PAPER[1] + HALF[1] - mm[..., 0] / 1000], -1)


def world_to_mm(xy):
    return np.stack([(PAPER[1] + HALF[1] - xy[..., 1]) * 1000,
                     (PAPER[0] + HALF[0] - xy[..., 0]) * 1000], -1)


def sample(a, x, y):
    """Bilinear lookup at many points (OpenCV remap needs both sides below 32768)."""
    n = len(x); w = 4096; pad = -n % w
    X = np.pad(x.astype(np.float32), (0, pad), mode="edge").reshape(-1, w)
    Y = np.pad(y.astype(np.float32), (0, pad), mode="edge").reshape(-1, w)
    o = cv2.remap(a, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return o.reshape(-1, *a.shape[2:])[:n].astype(np.float32)


class World:
    def __init__(self, seed=0, texture=None, crumple=1.0, gloss=1.0, encoder_noise_deg=0.1):
        self.rng = np.random.default_rng(seed)
        self.gloss, self.enc = gloss, np.radians(encoder_noise_deg)
        self.m = self._build()
        self.d = mujoco.MjData(self.m)
        self.qadr = np.array([self.m.joint(j).qposadr[0] for j in JOINTS])
        self.dadr = np.array([self.m.joint(j).dofadr[0] for j in JOINTS])
        self.lim = np.array([self.m.joint(j).range for j in JOINTS])
        self.cam = self.m.camera("eye").id
        self.paper_geom = self.m.geom("paper").id
        self.tex = texture
        self._crumple(crumple)
        r = self.rng                                 # lamp position is hidden from the controller
        a = r.uniform(-np.pi, np.pi)
        self.lamp = np.array([PAPER[0] + .16 * np.cos(a), .16 * np.sin(a), r.uniform(.50, .62)])
        self.m.geom("lamp").pos[:] = self.lamp
        self.R = {}
        self.set_joints(HOME)

    def _build(self):
        s = mujoco.MjSpec.from_file(str(ROOT / "assets/so101/so101.xml"))
        s.visual.global_.offwidth, s.visual.global_.offheight = 1920, 1200
        s.visual.map.znear = 0.02
        s.visual.headlight.ambient[:] = .35
        s.visual.headlight.diffuse[:] = .3
        s.visual.headlight.specular[:] = 0
        s.add_hfield(name="paper", nrow=NR, ncol=NC, size=[HALF[0], HALF[1], ZMAX, 0.001],
                     userdata=np.zeros(NR * NC))
        s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                      rgb1=[.86, .88, .88], rgb2=[.62, .67, .69], width=256, height=1536)
        w = s.worldbody
        G = mujoco.mjtGeom
        w.add_light(pos=[.1, .4, 1.2], dir=[0, -.3, -1], diffuse=[.6, .6, .6])
        w.add_geom(name="table", type=G.mjGEOM_BOX, size=[.45, .5, .02], pos=[.2, 0, -.02],
                   rgba=[.30, .37, .39, 1], contype=0, conaffinity=0)
        w.add_geom(name="paper", type=G.mjGEOM_HFIELD, hfieldname="paper", pos=[*PAPER, Z0],
                   rgba=[.93, .91, .84, 1], contype=0, conaffinity=0)
        w.add_geom(name="lamp", type=G.mjGEOM_SPHERE, size=[.025, 0, 0], pos=[0, 0, .55],
                   rgba=[1, .95, .7, 1], contype=0, conaffinity=0)
        s.body("base").pos[2] = RISER                # stand under the arm so it can see a full page
        w.add_geom(name="riser", type=G.mjGEOM_BOX, size=[.055, .06, RISER / 2], pos=[0, 0, RISER / 2],
                   rgba=[.2, .22, .25, 1], contype=0, conaffinity=0)
        g = s.body("gripper")
        # Camera tilted 20 degrees off the wrist axis: turning the wrist then sweeps it sideways,
        # which a 5-joint arm cannot otherwise do (203 of 240 test views reachable, against 43).
        g.add_camera(name="eye", pos=[-.003, .062, -.075], quat=[.98481, -.17365, 0, 0], fovy=FOVY)
        g.add_geom(type=G.mjGEOM_BOX, size=[.014, .014, .010], pos=[-.003, .062, -.062],
                   rgba=[.05, .05, .06, 1], contype=0, conaffinity=0, mass=.01)
        g.add_geom(type=G.mjGEOM_CYLINDER, size=[.007, .002, 0], pos=[-.003, .062, -.0725],
                   rgba=[.1, .25, .5, 1], contype=0, conaffinity=0, mass=.002)
        return s.compile()

    def _crumple(self, amount):
        r = self.rng
        x = np.linspace(-1, 1, NR)[:, None]          # hfield rows run along local y ...
        y = np.linspace(-1, 1, NC)[None, :]
        h = np.zeros((NR, NC))
        for _ in range(4):                            # sharp-ish folds
            a, c = r.uniform(0, np.pi), r.uniform(-.7, .7)
            h += r.uniform(.3, 1) * np.exp(-np.abs(np.cos(a) * x + np.sin(a) * y - c) / .16)
        n = cv2.GaussianBlur(r.normal(size=(NR, NC)), (0, 0), 7)
        h += 1.0 * n / np.abs(n).max()
        h = cv2.GaussianBlur(h, (0, 0), 2.5)
        h = (h - h.min()) / np.ptp(h)
        self.h = h * .55 * amount                     # fraction of ZMAX
        self.m.hfield_data[:] = np.clip(self.h, 0, 1).astype(np.float32).ravel()
        # hfield: columns along local x (HALF[0]), rows along local y (HALF[1])
        z = np.clip(self.h, 0, 1) * ZMAX
        self.gx = np.gradient(z, axis=1) / (2 * HALF[0] / (NC - 1))
        self.gy = np.gradient(z, axis=0) / (2 * HALF[1] / (NR - 1))

    # ---- robot -----------------------------------------------------------------
    def set_joints(self, q):
        self.q = np.array(q, float)
        self.d.qpos[self.qadr] = self.q
        mujoco.mj_forward(self.m, self.d)

    def solve(self, pos, target, tries=7):
        """Joint angles that put the camera at pos looking at target, or None."""
        q0 = self.q.copy()
        want = (target - pos) / np.linalg.norm(target - pos)
        seeds = [q0, HOME] + [np.array([np.arctan2(pos[1], pos[0]), a, b, c, w])
                              for a, b, c, w in [(-.8, .9, 1.2, 0), (-.3, .6, 1.3, 1.5), (-1.3, 1.5, .8, -1.5), (0, .2, 1.4, 0), (-.5, .5, .6, 0), (-1, .8, .6, 1.5)]]
        jp, jr, out = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv)), None
        for s in seeds[:tries + 1]:
            q = np.clip(s, self.lim[:, 0], self.lim[:, 1])
            for _ in range(70):
                self.set_joints(q)
                p = self.d.cam_xpos[self.cam]
                f = -self.d.cam_xmat[self.cam].reshape(3, 3)[:, 2]
                e = np.r_[pos - p, .15 * np.cross(f, want)]
                if np.linalg.norm(pos - p) < .003 and f @ want > .9995:
                    out = q.copy()
                    break
                mujoco.mj_jac(self.m, self.d, jp, jr, p, self.m.cam_bodyid[self.cam])
                J = np.r_[jp[:, self.dadr], .15 * jr[:, self.dadr]]
                q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 2e-5 * np.eye(6), e), -.25, .25),
                            self.lim[:, 0], self.lim[:, 1])
            if out is not None and self._clear():
                break
            out = None
        self.set_joints(q0)
        return out

    def _clear(self):
        """No part of the moving arm below the paper's highest fold."""
        ids = [self.m.body(b).id for b in ("wrist", "gripper", "moving_jaw_so101_v1")]
        return all(self.d.xpos[i][2] > .03 for i in ids) and self.d.site("gripperframe").xpos[2] > .014

    # ---- camera ----------------------------------------------------------------
    def _render(self, cam, w, h):
        if (w, h) not in self.R:
            self.R[w, h] = mujoco.Renderer(self.m, h, w)
        R = self.R[w, h]
        R.update_scene(self.d, cam)
        rgb = R.render().copy()
        R.enable_depth_rendering(); depth = R.render().copy(); R.disable_depth_rendering()
        R.enable_segmentation_rendering(); seg = R.render()[..., 0].copy(); R.disable_segmentation_rendering()
        return rgb, depth, seg

    def shoot(self, cam="eye", w=CW, h=CH, sensor=True):
        """Take a photo. Returns (image, camera pose as the robot believes it)."""
        c = self.m.camera(cam).id if isinstance(cam, str) else None
        rgb, depth, seg = self._render(cam, w, h)
        if c is not None:
            pos, mat = self.d.cam_xpos[c].copy(), self.d.cam_xmat[c].reshape(3, 3).copy()
            fovy = self.m.cam_fovy[c]
        else:
            g = self.R[w, h].scene.camera
            pos = (np.array(g[0].pos) + np.array(g[1].pos)) / 2
            f, u = np.array(g[0].forward), np.array(g[0].up)
            mat, fovy = np.stack([np.cross(f, u), u, -f], 1), self.m.vis.global_.fovy
        img = self._paper_optics(rgb.astype(np.float32), depth, seg == self.paper_geom, pos, mat, fovy)
        if sensor:
            dist = pos[2] / max(1e-3, mat[2, 2])
            blur = .75 + 5 * max(0, .11 / dist - 1) + .5 * max(0, dist / .24 - 1)
            img = cv2.GaussianBlur(img, (0, 0), blur)
            img += self.rng.normal(0, 3.0, img.shape).astype(np.float32)
        img = np.clip(img, 0, 255).astype(np.uint8)
        return img, self._believed_pose(c) if cam == "eye" else None

    def _believed_pose(self, c):
        """Forward kinematics from noisy encoders: the controller never sees the exact pose."""
        q = self.q.copy()
        self.set_joints(q + self.rng.normal(0, self.enc, 5))
        pose = self.d.cam_xpos[c].copy(), self.d.cam_xmat[c].reshape(3, 3).copy()
        self.set_joints(q)
        return pose

    def _paper_optics(self, img, depth, mask, pos, mat, fovy):
        if not mask.any():
            return img
        h, w = depth.shape
        f = h / 2 / np.tan(np.radians(fovy) / 2)
        ys, xs = np.nonzero(mask)
        z = depth[ys, xs]
        ray = np.stack([(xs - w / 2 + .5) / f, -(ys - h / 2 + .5) / f, -np.ones(len(xs))], -1)
        P = pos + (ray * z[:, None]) @ mat.T
        # paper normal from the height field
        c = ((P[:, 0] - PAPER[0]) / HALF[0] + 1) / 2 * (NC - 1)
        r = ((P[:, 1] - PAPER[1]) / HALF[1] + 1) / 2 * (NR - 1)
        samp = lambda a: sample(a.astype(np.float32), c, r)
        N = np.stack([-samp(self.gx), -samp(self.gy), np.ones(len(xs))], -1)
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        L = self.lamp - P; L /= np.linalg.norm(L, axis=1, keepdims=True)
        V = pos - P; V /= np.linalg.norm(V, axis=1, keepdims=True)
        H = L + V; H /= np.linalg.norm(H, axis=1, keepdims=True)
        spec = 330 * self.gloss * np.clip((N * H).sum(1), 0, 1) ** 240
        mm = world_to_mm(P[:, :2])
        t = self.tex
        sx, sy = t.shape[1] / 200, t.shape[0] / 140
        k = max(1.0, sx / (f / np.median(z) / 1000))          # texture pixels per camera pixel
        tt = cv2.GaussianBlur(t, (0, 0), .45 * k) if k > 1.1 else t
        col = sample(tt, mm[:, 0] * sx, mm[:, 1] * sy)
        lam = .30 + .62 * np.clip((N * L).sum(1), 0, 1)
        img[ys, xs] = col * lam[:, None] + spec[:, None]
        return img
