"""Package the already tested Blood outputs. No compilation or registry access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "dist"
DEST.mkdir(exist_ok=True)
version = "0.3.0"

if platform.machine().lower() not in ("x86_64", "amd64"):
    raise SystemExit("Release packaging currently supports x86-64 only")
tag, ext = {"win32": ("win_amd64", "dll"), "linux": ("linux_x86_64", "so")}[sys.platform]
with TemporaryDirectory(dir=DEST) as work:
    base = Path(work)
    pkg = base / "maskstride"
    pkg.mkdir()
    shutil.copyfile(ROOT / "maskstride.py", pkg / "__init__.py")
    shutil.copy(ROOT / f"_maskstride.{ext}", pkg)
    shutil.copyfile(ROOT / "maskstride_media.py", pkg / "_media.py")
    shutil.copy(ROOT / "process_video.py", pkg)
    helper = "_msbuffers.pyd" if sys.platform == "win32" else "_msbuffers.abi3.so"
    if sys.implementation.name != "cpython" or sys.version_info < (3, 11):
        raise SystemExit("Build the stable ABI wheel with CPython >= 3.11")
    shutil.copy(ROOT / helper, pkg)
    meta = base / f"maskstride-{version}.dist-info"
    meta.mkdir()
    shutil.copy(ROOT / "LICENSE", meta)
    shutil.copy(ROOT / "site/BLOOD-LICENSE.txt", meta)
    (meta / "METADATA").write_text(f"""Metadata-Version: 2.4
Name: maskstride
Version: {version}
Summary: Computer vision and mask overlap in Blood for x86-64-v3 CPUs
Author: Harshit Gupta
License-Expression: MIT
Project-URL: Homepage, https://maskstride.vercel.app/
Project-URL: Source, https://github.com/Bloodstride-Labs/maskstride
Project-URL: Issues, https://github.com/Bloodstride-Labs/maskstride/issues
Project-URL: Documentation, https://github.com/Bloodstride-Labs/maskstride/tree/v{version}#readme
Keywords: segmentation,computer-vision,contours,mask,iou,blood,video
Requires-Python: >=3.11
Requires-Dist: numpy>=1.26
Requires-Dist: Pillow>=11
Requires-Dist: av>=16
Description-Content-Type: text/markdown

# Maskstride {version}

Find connected regions in images and video, trace contours, and compute pairwise
IoU and Dice scores with a native Blood kernel and a NumPy interface.

**Platform requirements** · CPython 3.11+ and an x86-64-v3 processor, including
AVX2. Use Python 3.12+ for current camera device enumeration. Installations on
older CPUs are unsupported.

```python
import numpy as np
import maskstride as ms

mask = np.zeros((48, 64), dtype=np.uint8)
mask[8:20, 12:32] = 255
curves, hierarchy = ms.findContours(mask, ms.RETR_EXTERNAL)
print(ms.boundingRect(curves[0]))  # (12, 8, 20, 12)
print(ms.countNonZero(mask))       # 240
```

Try the camera-free demo with `python -m maskstride.process_video --pattern --output outlines.mp4`.
The video adapter uses FFmpeg via PyAV. Pillow handles image codecs.

[Image lab](https://maskstride.vercel.app/#vision) ·
[Video and contours](https://github.com/Bloodstride-Labs/maskstride/blob/v{version}/docs/video-and-contours.md) ·
[CPU benchmarks](https://github.com/Bloodstride-Labs/maskstride/blob/v{version}/BENCHMARKS.md)
""", encoding="utf8")
    (meta / "WHEEL").write_text(f"""Wheel-Version: 1.0
Generator: maskstride
Root-Is-Purelib: false
Tag: cp311-abi3-{tag}
""", encoding="utf8")
    subprocess.run([sys.executable, "-m", "wheel", "pack", str(base), "-d", str(DEST)], check=True)
