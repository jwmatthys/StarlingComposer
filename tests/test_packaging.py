import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

FREEZE_SCRIPT = Path(__file__).resolve().parents[1] / "packaging" / "freeze.py"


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
