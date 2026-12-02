import argparse
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import tomllib

root = Path(__file__).resolve().parents[1]
build = root / "build"
output = build / "packages"
app_version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"][
    "version"
]
libc, libc_version = platform.libc_ver()
if platform.machine() != "x86_64" or libc != "glibc" or not libc_version:
    raise RuntimeError("Linux packages require an x86-64 glibc build host")

parser = argparse.ArgumentParser()
parser.add_argument("--appimagetool", required=True, help="Path to the appimagetool executable")
parser.add_argument("--runtime", help="Path to an AppImage x86-64 runtime")
args = parser.parse_args()
output.mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory(prefix="linux-package-", dir=build) as temp:
    staging = Path(temp)
    appdir = staging / "StarlingComposer.AppDir"
    install = appdir / "opt" / "starlingcomposer"
    shutil.copytree(build / "frozen" / "StarlingComposer", install, symlinks=True)
    binary_dir = appdir / "usr" / "bin"
    binary_dir.mkdir(parents=True)
    (binary_dir / "starlingcomposer").symlink_to("../../opt/starlingcomposer/StarlingComposer")
    applications = appdir / "usr" / "share" / "applications"
    applications.mkdir(parents=True)
    icon_dir = appdir / "usr" / "share" / "icons" / "hicolor" / "scalable" / "apps"
    icon_dir.mkdir(parents=True)
    shutil.copy2(root / "packaging" / "starlingcomposer.desktop", applications)
    shutil.copy2(root / "packaging" / "starlingcomposer.svg", icon_dir)
    shutil.copy2(root / "packaging" / "starlingcomposer.desktop", appdir)
    shutil.copy2(root / "packaging" / "starlingcomposer.svg", appdir)
    app_run = appdir / "AppRun"
    app_run.write_text(
        '#!/bin/sh\nexec "$(dirname "$(readlink -f "$0")")/usr/bin/starlingcomposer" "$@"\n',
        encoding="utf-8",
    )
    app_run.chmod(0o755)
    appimage = output / f"StarlingComposer-{app_version}-x86_64.AppImage"
    command = [args.appimagetool]
    if args.runtime:
        command.extend(["--runtime-file", args.runtime])
    command.extend([str(appdir), str(appimage)])
    env = os.environ | {"ARCH": "x86_64", "APPIMAGE_EXTRACT_AND_RUN": "1"}
    subprocess.run(command, env=env, check=True)

    debdir = staging / "deb"
    debdir.mkdir()
    shutil.move(str(appdir / "opt"), debdir)
    shutil.move(str(appdir / "usr"), debdir)
    control = debdir / "DEBIAN"
    control.mkdir()
    (control / "control").write_text(
        f"Package: starlingcomposer\nVersion: {app_version}\nArchitecture: amd64\n"
        "Maintainer: Starling Composer contributors <noreply@github.com>\n"
        f"Depends: libc6 (>= {libc_version}), libglib2.0-0, libegl1, libgl1, libfontconfig1, "
        "libpulse0, libva-drm2, libva2, libx11-6, libx11-xcb1, libxrandr2, libxcb1, "
        "libxcb-cursor0, libxcb-icccm4, libxcb-image0, libxcb-keysyms1, "
        "libxcb-render-util0, libxcb-shape0, "
        "libxcb-xkb1, libxkbcommon0, "
        "libxkbcommon-x11-0\n"
        "Section: sound\nPriority: optional\n"
        "Description: Feature-driven audio recomposition\n"
        " Analyze, segment, and recombine audio by acoustic features.\n",
        encoding="utf-8",
    )
    deb = output / f"starlingcomposer_{app_version}_amd64.deb"
    subprocess.run(["dpkg-deb", "--build", "--root-owner-group", str(debdir), str(deb)], check=True)
