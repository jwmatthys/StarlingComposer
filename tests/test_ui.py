import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from starling_composer import algorithms
from starling_composer.models import Segment
from starling_composer.ui.main_window import MainWindow

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def window() -> Iterator[MainWindow]:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    app.processEvents()
    yield window
    window.close()


def test_window_starts_at_minimum_height(window: MainWindow) -> None:
    assert window.windowTitle() == "Starling Composer"
    assert window.height() == window.minimumSizeHint().height()


def test_analyze_requires_source_and_stays_disabled_while_busy(window: MainWindow) -> None:
    assert not window.analyze_button.isEnabled()
    window.source_input.setText("   ")
    assert not window.analyze_button.isEnabled()
    window.source_input.setText("source.wav")
    assert window.analyze_button.isEnabled()
    window._set_busy(True, "Working")
    window.source_input.setText("other.wav")
    assert not window.analyze_button.isEnabled()
    window._set_busy(False, "Ready")
    assert window.analyze_button.isEnabled()
    window.source_input.clear()
    assert not window.analyze_button.isEnabled()
    window._set_busy(True, "Working")
    window._set_busy(False, "Ready")
    assert not window.analyze_button.isEnabled()


def test_sensitivity_controls_stay_in_sync(window: MainWindow) -> None:
    window.sensitivity.setValue(73)
    assert window.sensitivity_spin.value() == 73
    window.sensitivity_spin.setValue(21)
    assert window.sensitivity.value() == 21
    window.method_combo.setCurrentText("Fixed duration")
    assert not window.sensitivity.isEnabled()
    assert not window.sensitivity_spin.isEnabled()
    window.method_combo.setCurrentText("Onsets")
    assert window.sensitivity_spin.isEnabled()


def test_analysis_summary_displays_actual_segment_extremes(window: MainWindow) -> None:
    segments = [
        Segment(i, 0, length, np.zeros(length), 1000, Path("x.wav"), {"RMS energy": np.zeros(1)})
        for i, length in enumerate((90, 250, 140))
    ]
    window._analysis_finished((segments, None))
    assert window.segment_summary.text() == (
        "Source segments: 3 · Shortest: 90.000 ms · Longest: 250.000 ms"
    )


def test_cluster_range_controls(window: MainWindow) -> None:
    assert not window.cluster_controls.isEnabled()
    assert (window.cluster_min_spin.value(), window.cluster_max_spin.value()) == (6, 10)
    window.algorithm_combo.setCurrentText("Markov transition")
    assert window.cluster_controls.isEnabled()
    window.cluster_min_spin.setValue(16)
    assert (window.cluster_min_spin.value(), window.cluster_max_spin.value()) == (16, 16)
    window.cluster_max_spin.setValue(5)
    assert (window.cluster_min_spin.value(), window.cluster_max_spin.value()) == (5, 5)


def test_render_uses_selected_cluster_range(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    segments = [
        Segment(i, 0, 100, np.full(100, i, dtype=np.float32), 1000, Path("x.wav"),
                {"RMS energy": np.asarray([i], dtype=np.float32)})
        for i in range(8)
    ]
    window._analysis_finished((segments, None))
    window.algorithm_combo.setCurrentText("Cluster then shuffle")
    window.cluster_min_spin.setValue(3)
    window.cluster_max_spin.setValue(5)
    window.seed_spin.setValue(0)
    counts = []
    original = algorithms._kmeans

    def record_count(matrix: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
        counts.append(count)
        return original(matrix, count, rng)

    monkeypatch.setattr(algorithms, "_kmeans", record_count)
    monkeypatch.setattr(window.pool, "start", lambda worker: worker.run())
    window._start_render()
    assert counts == [5]
    assert window.rendered_path is not None
    assert window.rendered_path.is_file()


def test_loudness_limit_requires_source_rms_and_resets_after_reanalysis(
    window: MainWindow,
) -> None:
    assert not window.limit_rms_check.isEnabled()
    segment = Segment(0, 0, 100, np.zeros(100), 1000, Path("x.wav"), {
        "RMS energy": np.asarray([0.1]),
        "Spectral centroid": np.asarray([1.0]),
    })
    window._analysis_finished(([segment], None))
    assert window.limit_rms_check.isEnabled()
    window.limit_rms_check.setChecked(True)
    rms_feature = next(
        check for check in window.composition_feature_checks if check.text() == "RMS energy"
    )
    rms_feature.setChecked(False)
    assert window.limit_rms_check.isEnabled()
    window._set_busy(True, "Working")
    assert not window.limit_rms_check.isEnabled()
    assert window.limit_rms_check.isChecked()
    window._set_busy(False, "Ready")
    segment.features.pop("RMS energy")
    window._analysis_finished(([segment], None))
    assert not window.limit_rms_check.isEnabled()
    assert not window.limit_rms_check.isChecked()


def test_render_applies_loudness_limit_without_using_rms_for_sort(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    segments = [
        Segment(i, 0, 100, np.full(100, 0.1), 1000, Path("x.wav"), {
            "RMS energy": np.asarray([rms]),
            "Spectral centroid": np.asarray([i]),
        })
        for i, rms in enumerate((0.1, 0.8))
    ]
    window._analysis_finished((segments, None))
    for check in window.composition_feature_checks:
        check.setChecked(check.text() == "Spectral centroid")
    window.limit_rms_check.setChecked(True)
    result = []
    original = window._render_finished

    def capture_result(value: object) -> None:
        result.append(value)
        original(value)

    monkeypatch.setattr(window, "_render_finished", capture_result)
    monkeypatch.setattr(window.pool, "start", lambda worker: worker.run())
    window._start_render()
    assert [segment.index for segment in result[0][0].segments] == [0, 0]
