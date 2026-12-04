import shutil
import subprocess
import sys
from pathlib import Path

strip_binaries = sys.platform == "darwin"
if strip_binaries and shutil.which("strip") is None:
    raise RuntimeError("Building on macOS requires the strip tool")

root = Path(__file__).resolve().parents[1]
work = root / "build" / "pyinstaller"
work.mkdir(parents=True, exist_ok=True)
icon_args = []
if sys.platform == "darwin":
    icon = work / "starlingcomposer.icns"
    subprocess.run(
        [sys.executable, str(root / "packaging" / "build_macos_icon.py"), str(icon)],
        check=True,
        cwd=root,
    )
    icon_args = ["--icon", str(icon)]
subprocess.run(
    [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--windowed",
        *(["--strip"] if strip_binaries else []),
        *icon_args,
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
