import shutil
import subprocess
import sys
from pathlib import Path

strip_binaries = sys.platform in {"linux", "darwin"}
if strip_binaries and shutil.which("strip") is None:
    raise RuntimeError("Building on Linux or macOS requires the strip tool")

root = Path(__file__).resolve().parents[1]
work = root / "build" / "pyinstaller"
work.mkdir(parents=True, exist_ok=True)
subprocess.run(
    [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--windowed",
        *(["--strip"] if strip_binaries else []),
        "--name",
        "StarlingComposer",
        "--paths",
        str(root / "src"),
        "--recursive-copy-metadata",
        "starlingcomposer",
        "--add-data",
        f"{root / 'LICENSE'}:.",
        "--distpath",
        str(root / "build" / "frozen"),
        "--workpath",
        str(work),
        "--specpath",
        str(work),
        str(root / "packaging" / "launcher.py"),
    ],
    check=True,
    cwd=root,
)
