"""Build the Blood library from this folder. No dependency downloads."""
from pathlib import Path
import subprocess
import sys
import sysconfig

root = Path(__file__).resolve().parent
ext = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")


def run(*cmd, cwd=root):
    print(">", *cmd, flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


for verb in ("check", "lint", "test"):
    run("blood", verb, cwd=root / "native")
run("blood", "build", "maskstride", "--emit", "cdylib", "--emit-header", "../maskstride.h",
    "-o", "../_maskstride" + ext, cwd=root / "native")

# The optional buffer bridge only handles CPython argument marshaling.
# Keep ctypes available for other interpreters and source-only installations.
if (sys.implementation.name == "cpython" and sys.version_info >= (3, 11)
        and not sysconfig.get_config_var("Py_GIL_DISABLED")):
    include = sysconfig.get_path("include")
    if sys.platform == "win32":
        run("clang", "-shared", "-O3", "-fuse-ld=lld", "-I" + include,
            "bindings/buffers.c", "_maskstride.lib", str(Path(sys.base_prefix) / "libs/python3.lib"),
            "-o", "_msbuffers.pyd")
    elif sys.platform == "linux":
        run("clang", "-shared", "-fPIC", "-O3", "-I" + include,
            "bindings/buffers.c", "-L.", "-l:_maskstride.so", "-Wl,-rpath,$ORIGIN",
            "-o", "_msbuffers.abi3.so")
