"""Download the open-source files this project uses: the SO-101 arm model and two fonts.

  python get_assets.py

The arm comes from MuJoCo Menagerie (Apache 2.0) at a fixed commit. The fonts are Kalam and Barlow (SIL Open Font License).
"""
import io
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parent
COMMIT = "0b8773ab17a2472e819ac366cd9f73d4df352435"
NPM = "https://registry.npmjs.org/@fontsource/{0}/-/{0}-5.3.1.tgz"
FONTS = [("kalam", "kalam-latin-400-normal", "assets/fonts/kalam.ttf"), ("barlow", "barlow-latin-500-normal", "video/fonts/b5.ttf"),
         ("barlow", "barlow-latin-600-normal", "video/fonts/b6.ttf"),
         ("barlow-semi-condensed", "barlow-semi-condensed-latin-700-normal", "video/fonts/c7.ttf")]


def arm():
    to = ROOT / "assets/so101"
    if (to / "so101.xml").exists():
        return
    with tempfile.TemporaryDirectory() as d:
        git = lambda *a: subprocess.run(["git", "-C", d, *a], check=True)
        git("init", "-q")
        git("remote", "add", "origin", "https://github.com/google-deepmind/mujoco_menagerie.git")
        git("sparse-checkout", "set", "robotstudio_so101")
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
        git("checkout", "-q", "FETCH_HEAD")
        shutil.copytree(Path(d) / "robotstudio_so101", to)


def fonts():
    for package, name, out in FONTS:
        out = ROOT / out
        if out.exists():
            continue
        with urllib.request.urlopen(NPM.format(package)) as r:
            files = tarfile.open(fileobj=io.BytesIO(r.read()))
        f = TTFont(io.BytesIO(files.extractfile(f"package/files/{name}.woff").read()))
        f.flavor = None
        out.parent.mkdir(parents=True, exist_ok=True)
        f.save(out)


if __name__ == "__main__":
    arm()
    fonts()
    print("Assets ready")
