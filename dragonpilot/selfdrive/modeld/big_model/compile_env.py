"""
dp - the environment compile_model.py compiles for the chestnut in.

The flags are those comma's chestnut models are built with (sunnypilot-build-model.yaml), on the real device instead of
its mock. The compiler is LLVM's AMDGPU target: AGNOS' own LLVM when it knows the RX 9060's gfx1200, else LLVM 22 from
apt.llvm.org, unpacked next to the models and checked by SHA-256 (the package TonyBinheWu's sunnypilot fork pins).
"""
import ctypes
import hashlib
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.request
from pathlib import Path

from openpilot.common.basedir import BASEDIR
from dragonpilot.selfdrive.modeld.big_model import store
from dragonpilot.selfdrive.modeld.big_model.download import Cancelled

DEVICE = "USB+AMD:LLVM"
FLAGS = {"FLOAT16": "1", "JIT_BATCH_SIZE": "0", "GMMU": "0", "CHECK_OOB": "0", "TC_OPT": "2", "TC_MIN_GLOBALS": "32",
         # 100 W and the clocks left to the GPU, as when driving. Without a limit tinygrad pins the top clocks, which a car's 12 V
         # may not supply: chx2025 measured the eGPU dropping out after about 165 s of compiling
         "AM_POWER_LIMIT": "100",
         # one compiler process. The default is one per core, which took 0.5 GB instead of 0.2 GB and was not faster
         "PARALLEL": "0"}
MIN_LLVM = 19  # the first release with a complete gfx1200

LLVM_NAME = "libLLVM.so.22.1"
PACKAGES = (
  # url, package sha256, library, library sha256
  ("https://apt.llvm.org/noble/pool/main/l/llvm-toolchain-22/libllvm22_22.1.8~++20260714014902+ca7933e47d3a-1~exp1~20260714135019.80_arm64.deb",
   "73dd23fb06588c63b3e6ddb9f35c464e874e0967a88b706c97eb64ddb8580970", LLVM_NAME,
   "901f390e839b2168fa97c1b30af3a9c97e187a3af35bc1cafd1f4bd188dd9e0b"),
  ("https://ports.ubuntu.com/ubuntu-ports/pool/universe/z/z3/libz3-4_4.8.12-3.1build1_arm64.deb",
   "7297a82d2c3eee4909108ddfb4d11a04cae10868ad03ee469efed0e9f8250959", "libz3.so.4",
   "ab6047880a8135653710cfeb65df78e3c5e289910ba8ff310f7e82a4d97bec74"),
)


def llvm_version(path: str) -> int:
  """The major version of an LLVM that can compile for AMD GPUs, else 0."""
  try:
    lib = ctypes.CDLL(path)
    lib.LLVMInitializeAMDGPUTarget  # noqa: B018  (AttributeError when it was built without the target)
    major, minor, patch = (ctypes.c_uint() for _ in range(3))
    lib.LLVMGetVersion(ctypes.byref(major), ctypes.byref(minor), ctypes.byref(patch))
    return major.value
  except (OSError, AttributeError):
    return 0


def system_llvm() -> str | None:
  found = []
  for folder in ("/usr/lib", "/usr/local/lib", "/lib", f"/usr/lib/{platform.machine()}-linux-gnu", *map(str, Path("/usr/lib").glob("llvm-*/lib"))):
    try:
      found += [str(Path(folder) / name) for name in os.listdir(folder) if re.fullmatch(r"libLLVM(-\d+)?\.so[.0-9]*", name)]
    except OSError:
      continue
  # by the version in the name, so only the one that is used gets loaded into this process
  real = {os.path.realpath(p) for p in found}
  numbered = sorted(((int(m[1]), p) for p in real if (m := re.search(r"(\d+)", Path(p).name.removeprefix("libLLVM")))), reverse=True)
  return next((path for version, path in numbered if version >= MIN_LLVM and llvm_version(path) >= MIN_LLVM), None)


def _sha256(path: Path) -> str:
  with open(path, "rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def installed_llvm(cancel: threading.Event) -> str:
  """LLVM 22 for the comma's Ubuntu 24.04 userspace, extracted without installing a system package."""
  if platform.machine() != "aarch64":
    raise RuntimeError("no LLVM that can compile for the eGPU")
  folder = store.root() / "llvm"
  folder.mkdir(parents=True, exist_ok=True)
  for url, package_hash, library, library_hash in PACKAGES:
    target = folder / library
    if target.is_file() and _sha256(target) == library_hash:
      continue
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
      package = Path(tmp) / "package.deb"
      with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dragonpilot"}), timeout=60) as response, open(package, "wb") as f:
        while block := response.read(1 << 20):
          if cancel.is_set():
            raise Cancelled
          f.write(block)
      if _sha256(package) != package_hash:
        raise RuntimeError(f"the download of {library} is damaged")
      subprocess.run(["dpkg-deb", "--extract", str(package), tmp], check=True)
      extracted = Path(tmp) / "usr/lib/aarch64-linux-gnu" / library
      if _sha256(extracted) != library_hash:
        raise RuntimeError(f"{library} differs from the pinned one")
      shutil.move(str(extracted.resolve()), target)
  return str(folder / LLVM_NAME)


def environment(cancel: threading.Event) -> dict[str, str]:
  env = {k: v for k, v in os.environ.items() if k not in ("DEV", "DEBUG", "BEAM")}
  llvm = system_llvm()
  if llvm is None:
    llvm = installed_llvm(cancel)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(Path(llvm).parent), env.get("LD_LIBRARY_PATH"))))
  store.cache_dir().mkdir(parents=True, exist_ok=True)
  return env | FLAGS | {
    "DEV": DEVICE,
    "LLVM_PATH": llvm,
    "PYTHONPATH": os.pathsep.join((BASEDIR, os.path.join(BASEDIR, "tinygrad_repo"))),
    "PYTHONUNBUFFERED": "1",
    "XDG_CACHE_HOME": str(store.cache_dir()),  # modeld uses the same: the GPU firmware has to be there without network
    "TMPDIR": str(store.root()),
  }
