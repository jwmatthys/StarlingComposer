import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication, QProxyStyle, QStyle, QStyleFactory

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


def test_recomposition_method_labels_and_tooltips(window: MainWindow) -> None:
    expected = [
        ("Feature sort", "Feature Gradient"),
        ("Nearest-neighbor walk", "Random Walk"),
        ("Similarity clump walk", "Motif Wander"),
        ("Lévy flight", "Lévy Flight"),
        ("Markov transition", "Style Imitation"),
        ("Similarity mashup", "Self-Imitation"),
        ("Cluster then shuffle", "Section Shuffle"),
        ("Random with constraints", "Fragmentation"),
        ("Target-audio concatenative resynthesis", "Target Audio Imitation"),
    ]
    assert window.algorithm_combo.count() == len(expected)
    for index, (identifier, label) in enumerate(expected):
        assert window.algorithm_combo.itemText(index) == label
        assert window.algorithm_combo.itemData(index) == identifier
        window.algorithm_combo.setCurrentIndex(index)
        assert window.algorithm_combo.toolTip() == algorithms.ALGORITHM_DESCRIPTIONS[identifier]
        assert window.cluster_controls.isEnabled() == (
            identifier in {"Markov transition", "Cluster then shuffle"}
        )
        assert window.sort_feature_combo.isEnabled() == (identifier == "Feature sort")
        assert window.target_group.isVisible() == (
            identifier == "Target-audio concatenative resynthesis"
        )


@pytest.mark.parametrize(("identifier", "label"), algorithms.ALGORITHM_LABELS.items())
def test_render_dispatches_selected_method(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, identifier: str, label: str
) -> None:
    segments = [
        Segment(i, i * 100, (i + 1) * 100, np.full(100, i / 10), 1000, Path("x.wav"),
                {"RMS energy": np.asarray([i / 10])})
        for i in range(4)
    ]
    window._analysis_finished((segments, list(reversed(segments))))
    window.algorithm_combo.setCurrentText(label)
    result = []
    original = window._render_finished

    def capture_result(value: object) -> None:
        result.append(value)
        original(value)

    monkeypatch.setattr(window, "_render_finished", capture_result)
    monkeypatch.setattr(window.pool, "start", lambda worker: worker.run())
    window._start_render()
    assert result[0][0].algorithm == identifier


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
    window.algorithm_combo.setCurrentText("Style Imitation")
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
    window.algorithm_combo.setCurrentText("Section Shuffle")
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
    assert not window.render_button.isEnabled()
    window.seed_spin.setValue(1)
    assert window.render_button.isEnabled()
    window._start_render()
    assert len(counts) == 2
    assert not window.render_button.isEnabled()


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


def test_render_button_marks_changed_options_and_files(window: MainWindow) -> None:
    assert window.render_button.text() == "Render composition"
    initial_geometry = window.render_button.geometry()
    window.source_input.setText("source.wav")
    window.seed_spin.setValue(1)
    assert window.render_button.text() == "Render composition"
    assert not window.render_button.accented
    segment = Segment(0, 0, 100, np.zeros(100), 1000, Path("source.wav"), {
        "RMS energy": np.asarray([0.1]),
    })
    window._analysis_finished(([segment], None))
    assert window.render_button.isEnabled()
    window._render_finished((algorithms.compose([segment], "Feature sort", ["RMS energy"]),
                             Path("render.wav")))
    assert window.render_button.text() == "Render composition"
    assert not window.render_button.accented
    assert not window.render_button.isEnabled()
    window.crossfade_spin.setValue(100)
    assert window.render_button.text() == "Re-render composition"
    assert window.render_button.accented
    assert window.render_button.isEnabled()
    QApplication.processEvents()
    assert window.render_button.geometry() == initial_geometry
    window._render_finished((algorithms.compose([segment], "Feature sort", ["RMS energy"]),
                             Path("render.wav")))
    assert not window.render_button.isEnabled()
    window.target_input.setText("target.wav")
    assert window.render_button.text() == "Re-render composition"
    assert window.render_button.isEnabled()


def test_render_button_keeps_native_shape_and_size_when_accented(window: MainWindow) -> None:
    segment = Segment(0, 0, 100, np.zeros(100), 1000, Path("source.wav"), {
        "RMS energy": np.asarray([0.1]),
    })
    window._analysis_finished(([segment], None))
    window._render_finished((algorithms.compose([segment], "Feature sort", ["RMS energy"]),
                             Path("render.wav")))
    QApplication.processEvents()
    before_hint = window.render_button.sizeHint()
    before_rect = window.render_button.geometry()
    normal = window.render_button.grab().toImage()
    window.seed_spin.setValue(42)
    QApplication.processEvents()
    accented = window.render_button.grab().toImage()
    assert window.render_button.sizeHint() == before_hint
    assert window.render_button.geometry() == before_rect
    assert window.render_button.styleSheet() == ""
    x, y = 10, accented.height() // 2
    assert accented.pixelColor(x, y).blue() > normal.pixelColor(x, y).blue() or (
        accented.pixelColor(x, y).blue() > accented.pixelColor(x, y).red()
    )
    assert accented.pixelColor(0, 0) == normal.pixelColor(0, 0)


def test_accented_button_uses_native_label_alignment(window: MainWindow) -> None:
    class RecordingStyle(QProxyStyle):
        def __init__(self) -> None:
            super().__init__(QStyleFactory.create("Fusion"))
            self.label_rects = []

        def drawControl(self, element, option, painter, widget=None) -> None:
            if element == QStyle.CE_PushButtonLabel and widget is window.render_button:
                self.label_rects.append(QRect(option.rect))
            super().drawControl(element, option, painter, widget)

    style = RecordingStyle()
    style.setParent(window.render_button)
    window.render_button.setStyle(style)
    window.render_button.setEnabled(True)
    window.render_button.setText("Re-render composition")
    window.render_button.grab()
    assert style.label_rects
    native_rect = style.label_rects[-1]
    style.label_rects.clear()
    window.render_button.set_accented(True)
    window.render_button.grab()
    assert style.label_rects[-1] == native_rect


@pytest.mark.parametrize(
    "change",
    [
        lambda w: w.algorithm_combo.setCurrentText("Random Walk"),
        lambda w: w.seed_spin.setValue(42),
        lambda w: w.cluster_min_spin.setValue(7),
        lambda w: w.cluster_max_spin.setValue(11),
        lambda w: w.crossfade_spin.setValue(100),
        lambda w: w.target_duration_input.setText("0:10"),
        lambda w: w.reverse_check.setChecked(True),
        lambda w: w.limit_rms_check.setChecked(True),
        lambda w: w.composition_feature_checks[0].setChecked(False),
        lambda w: w.sort_feature_combo.setCurrentIndex(1),
    ],
)
def test_recomposition_options_mark_render_stale(window: MainWindow, change) -> None:
    segment = Segment(0, 0, 100, np.zeros(100), 1000, Path("source.wav"), {
        "RMS energy": np.asarray([0.1]),
        "Spectral centroid": np.asarray([1.0]),
    })
    window._analysis_finished(([segment], None))
    window._render_finished((algorithms.compose([segment], "Feature sort", ["RMS energy"]),
                             Path("render.wav")))
    change(window)
    assert window.render_button.text() == "Re-render composition"
    assert window.render_button.isEnabled()


def test_changes_during_render_keep_button_marked_stale(window: MainWindow) -> None:
    segment = Segment(0, 0, 100, np.zeros(100), 1000, Path("source.wav"), {
        "RMS energy": np.asarray([0.1]),
    })
    window._analysis_finished(([segment], None))
    window._render_revision = window._composition_revision
    window.seed_spin.setValue(42)
    window._render_finished((algorithms.compose([segment], "Feature sort", ["RMS energy"]),
                             Path("render.wav")))
    assert window.render_button.text() == "Re-render composition"
    assert window.render_button.isEnabled()


def test_render_button_stays_disabled_during_work_after_options_change(window: MainWindow) -> None:
    segment = Segment(0, 0, 100, np.zeros(100), 1000, Path("source.wav"), {
        "RMS energy": np.asarray([0.1]),
    })
    window._analysis_finished(([segment], None))
    window._render_finished((algorithms.compose([segment], "Feature sort", ["RMS energy"]),
                             Path("render.wav")))
    window._set_busy(True, "Working")
    window.seed_spin.setValue(42)
    assert not window.render_button.isEnabled()
    window._set_busy(False, "Ready")
    assert window.render_button.isEnabled()


def test_changing_source_requires_new_analysis(window: MainWindow) -> None:
    segment = Segment(0, 0, 100, np.zeros(100), 1000, Path("source.wav"), {
        "RMS energy": np.asarray([0.1]),
    })
    window._analysis_finished(([segment], [segment]))
    window.source_input.setText("new-source.wav")
    assert not window.segments
    assert window.target_segments is None
    assert not window.render_button.isEnabled()


def test_audio_changes_discard_inflight_analysis(window: MainWindow) -> None:
    segment = Segment(0, 0, 100, np.zeros(100), 1000, Path("source.wav"), {
        "RMS energy": np.asarray([0.1]),
    })
    source_revision = window._source_revision
    window.source_input.setText("new-source.wav")
    window._source_analysis_finished(([segment], None), source_revision)
    assert not window.segments
    window._analysis_finished(([segment], None))
    target_revision = window._target_revision
    window.target_input.setText("new-target.wav")
    window._checked_target_analysis_finished(
        [segment], window._source_revision, target_revision
    )
    assert window.target_segments is None
