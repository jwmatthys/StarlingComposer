import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

FREEZE_SCRIPT = Path(__file__).resolve().parents[1] / "packaging" / "freeze.py"
WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "packages.yml"


@pytest.mark.parametrize(
    ("platform", "uses_strip"),
    [("linux", False), ("darwin", True), ("win32", False)],
)
def test_freeze_strips_supported_platforms(
    monkeypatch: pytest.MonkeyPatch, platform: str, uses_strip: bool
) -> None:
    run = Mock()
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/strip")
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: None)
    monkeypatch.setattr(subprocess, "run", run)

    runpy.run_path(str(FREEZE_SCRIPT))

    assert ("--strip" in run.call_args.args[0]) is uses_strip


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_freeze_uses_macos_icon_only_on_macos(
    monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    run = Mock()
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/strip")
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: None)
    monkeypatch.setattr(subprocess, "run", run)

    runpy.run_path(str(FREEZE_SCRIPT))

    command = run.call_args.args[0]
    if platform == "darwin":
        icon = command[command.index("--icon") + 1]
        assert icon.endswith("starlingcomposer.icns")
        assert run.call_args_list[0].args[0][1:] == [
            str(FREEZE_SCRIPT.parent / "build_macos_icon.py"),
            icon,
        ]
    else:
        assert "--icon" not in command
        assert run.call_count == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="requires macOS iconutil")
def test_macos_icon_uses_linux_svg(tmp_path: Path) -> None:
    from PySide6.QtGui import QImage

    icon = tmp_path / "starlingcomposer.icns"
    subprocess.run(
        [sys.executable, str(FREEZE_SCRIPT.parent / "build_macos_icon.py"), str(icon)],
        check=True,
    )
    iconset = tmp_path / "extracted.iconset"
    subprocess.run(["iconutil", "-c", "iconset", str(icon), "-o", str(iconset)], check=True)
    image = QImage(str(iconset / "icon_512x512@2x.png"))
    assert (image.width(), image.height()) == (1024, 1024)
    assert image.pixelColor(0, 0).alpha() == 0
    assert image.pixelColor(512, 512).name() == "#72d8ce"
    assert image.pixelColor(128, 128).name() == "#22364d"


def test_freeze_reports_missing_strip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("shutil.which", lambda _: None)
    with pytest.raises(RuntimeError, match="requires the strip tool"):
        runpy.run_path(str(FREEZE_SCRIPT))


def test_freeze_linux_does_not_require_strip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: None)
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)

    runpy.run_path(str(FREEZE_SCRIPT))

    assert "--strip" not in run.call_args.args[0]


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("bash"), reason="requires Bash")
@pytest.mark.parametrize(
    ("normal_status", "forced_status", "expected_status", "expected_calls"),
    [
        (0, 0, 0, ["detach"]),
        (16, 0, 0, ["detach", "detach -force"]),
        (16, 1, 1, ["detach", "detach -force"]),
    ],
)
def test_macos_detach_retries_busy_image(
    tmp_path: Path,
    normal_status: int,
    forced_status: int,
    expected_status: int,
    expected_calls: list[str],
) -> None:
    detach = next(
        line.strip()
        for line in WORKFLOW.read_text().splitlines()
        if line.strip().startswith("hdiutil detach ")
    )
    script = f"""
        RUNNER_TEMP="$1"
        hdiutil() {{
            printf '%s\\n' "$*" >> "$RUNNER_TEMP/calls"
            if [ "$2" = "-force" ]; then return {forced_status}; fi
            return {normal_status}
        }}
        {detach}
    """
    result = subprocess.run(["bash", "-c", script, "bash", str(tmp_path)], check=False)

    assert result.returncode == expected_status
    assert (tmp_path / "calls").read_text().splitlines() == [
        f"{call} {tmp_path}/starlingcomposer-dmg" for call in expected_calls
    ]
