"""Build the zero-dependency Rust C-ABI library and install it into air_hockey/native/."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATE_DIR = ROOT / "rust" / "air_hockey_core_rs"
TARGET_DIR = CRATE_DIR / "target" / "release"
NATIVE_DIR = ROOT / "air_hockey" / "native"


def main() -> int:
    cmd = ["cargo", "build", "--release", "--manifest-path", str(CRATE_DIR / "Cargo.toml")]
    print("+", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(ROOT))

    if sys.platform == "darwin":
        src = TARGET_DIR / "lib_core_rs.dylib"
        ext = "dylib"
    elif sys.platform == "win32":
        src = TARGET_DIR / "_core_rs.dll"
        ext = "dll"
    else:
        src = TARGET_DIR / "lib_core_rs.so"
        ext = "so"

    if not src.is_file():
        raise FileNotFoundError(f"Built library not found: {src}")

    arch = platform.machine().lower() or "unknown"
    NATIVE_DIR.mkdir(parents=True, exist_ok=True)
    dst = NATIVE_DIR / f"lib_core_rs_{arch}.{ext}"
    shutil.copy2(src, dst)
    print(f"Installed {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
