"""Build the Blood library from this folder. No dependency downloads."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
ext = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")


def run(*cmd, cwd=root):
    print(">", *cmd, flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


for verb in ("check", "lint", "test"):
    run("blood", verb, cwd=root / "native")
run("blood", "build", "maskstride", "--emit", "cdylib", "--emit-header", "../maskstride.h",
    "-o", "../_maskstride" + ext, cwd=root / "native")
