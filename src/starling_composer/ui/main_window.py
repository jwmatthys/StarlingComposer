import re
import secrets
import shutil
import tempfile
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, QUrl, Signal, Slot
from PySide6.QtGui import QColor, QPainter, QPalette, QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionButton,
    QVBoxLayout,
    QWidget,
)

from ..algorithms import ALGORITHM_DESCRIPTIONS, ALGORITHM_LABELS
from ..features import FEATURE_DESCRIPTIONS, FEATURE_NAMES
from ..models import Segment
from ..pipeline import analyze, build_and_export
from ..segmentation import SEGMENTATION_METHODS

TARGET_ALGORITHMS = {"Target-audio concatenative resynthesis"}
TARGET_REQUIRED_ALGORITHMS = {"Target-audio concatenative resynthesis"}


class RenderButton(QPushButton):
    def __init__(self) -> None:
        super().__init__("Render composition")
        self.accented = False

    def sizeHint(self) -> QSize:
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = "Re-render composition"
        text_size = self.fontMetrics().size(Qt.TextShowMnemonic, option.text)
        return super().sizeHint().expandedTo(
            self.style().sizeFromContents(QStyle.CT_PushButton, option, text_size, self)
        )

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def paintEvent(self, event) -> None:
        if not self.accented or not self.isEnabled():
            super().paintEvent(event)
            return
        option = QStyleOptionButton()
        self.initStyleOption(option)
        ratio = self.devicePixelRatioF()
        background = QPixmap(self.size() * ratio)
        background.setDevicePixelRatio(ratio)
        background.fill(Qt.transparent)
        painter = QPainter(background)
        self.style().drawControl(QStyle.CE_PushButtonBevel, option, painter, self)
        painter.setCompositionMode(QPainter.CompositionMode_SourceAtop)
        painter.fillRect(self.rect(), QColor(0, 120, 212, 210))
        painter.end()
        painter = QPainter(self)
        painter.drawPixmap(0, 0, background)
        option.palette.setColor(QPalette.ButtonText, Qt.white)
        option.rect = self.style().subElementRect(QStyle.SE_PushButtonContents, option, self)
        self.style().drawControl(QStyle.CE_PushButtonLabel, option, painter, self)
        painter.end()

    def set_accented(self, accented: bool) -> None:
        self.accented = accented
        self.update()


class WorkerSignals(QObject):
    started = Signal(str)
    finished = Signal(object)
    failed = Signal(str)


class AnalysisWorker(QRunnable):
    def __init__(
        self,
        source: Path,
        features: list[str],
        method: str,
        sensitivity: float,
        min_duration: float,
        fixed_duration: float,
        max_duration: float,
        target: Path | None,
    ) -> None:
        super().__init__()
        self.signals = WorkerSignals()
        self.source = source
        self.features = features
        self.method = method
        self.sensitivity = sensitivity
        self.min_duration = min_duration
        self.fixed_duration = fixed_duration
        self.max_duration = max_duration
        self.target = target

    @Slot()
    def run(self) -> None:
        try:
            self.signals.started.emit("Analyzing source audio…")
            _, segments = analyze(
                self.source,
                self.features,
                self.method,
                self.sensitivity,
                self.min_duration,
                self.fixed_duration,
                self.max_duration,
            )
            target_segments = None
            if self.target:
                self.signals.started.emit("Analyzing target audio…")
                _, target_segments = analyze(
                    self.target,
                    self.features,
                    self.method,
                    self.sensitivity,
                    self.min_duration,
                    self.fixed_duration,
                    self.max_duration,
                )
            self.signals.finished.emit((segments, target_segments))
        except Exception as error:
            self.signals.failed.emit(f"{type(error).__name__}: {error}")


class RenderWorker(QRunnable):
    def __init__(
        self,
        segments: list[Segment],
        target_segments: list[Segment] | None,
        features: list[str],
        algorithm: str,
        output: Path,
        seed: int,
        reverse: bool,
        crossfade_ms: float,
        clusters: int | tuple[int, int],
        target_duration: float | None,
        limit_rms_jumps: bool,
    ) -> None:
        super().__init__()
        self.signals = WorkerSignals()
        self.arguments = (
            segments,
            features,
            algorithm,
            output,
        )
        self.options = {
            "seed": seed,
            "reverse": reverse,
            "crossfade_ms": crossfade_ms,
            "target_segments": target_segments,
            "clusters": clusters,
            "write_manifest": False,
            "target_duration": target_duration,
            "limit_rms_jumps": limit_rms_jumps,
        }

    @Slot()
    def run(self) -> None:
        try:
            self.signals.started.emit("Composing and rendering audio…")
            composition, output = build_and_export(*self.arguments, **self.options)
            self.signals.finished.emit((composition, output))
        except Exception as error:
            self.signals.failed.emit(f"{type(error).__name__}: {error}")


class TargetAnalysisWorker(QRunnable):
    def __init__(
        self,
        target: Path,
        features: list[str],
        method: str,
        sensitivity: float,
        min_duration: float,
        fixed_duration: float,
        max_duration: float,
    ) -> None:
        super().__init__()
        self.signals = WorkerSignals()
        self.arguments = (
            target,
            features,
            method,
            sensitivity,
            min_duration,
            fixed_duration,
            max_duration,
        )

    @Slot()
    def run(self) -> None:
        try:
            self.signals.started.emit("Analyzing target audio…")
            _, segments = analyze(*self.arguments)
            self.signals.finished.emit(segments)
        except Exception as error:
            self.signals.failed.emit(f"{type(error).__name__}: {error}")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Starling Composer")
        self.segments: list[Segment] = []
        self.target_segments: list[Segment] | None = None
        self.pool = QThreadPool.globalInstance()
        self._workers: set[QRunnable] = set()
        self._busy = False
        self.rendered_path: Path | None = None
        self._composition_revision = 0
        self._render_revision: int | None = None
        self._last_rendered_revision: int | None = None
        self._has_rendered = False
        self._source_revision = 0
        self._target_revision = 0
        self._temp_directory: tempfile.TemporaryDirectory[str] | None = None
        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_output)
        self.player.playbackStateChanged.connect(self._playback_state_changed)
        self._build_ui()
        self.source_input.textChanged.connect(self._source_input_changed)
        self.target_input.textChanged.connect(self._mark_composition_changed)
        self.algorithm_combo.currentTextChanged.connect(self._mark_composition_changed)
        self.sort_feature_combo.currentTextChanged.connect(self._mark_composition_changed)
        for spin in (self.seed_spin, self.cluster_min_spin, self.cluster_max_spin,
                     self.crossfade_spin):
            spin.valueChanged.connect(self._mark_composition_changed)
        self.target_duration_input.textChanged.connect(self._mark_composition_changed)
        for check in (self.reverse_check, self.limit_rms_check, *self.composition_feature_checks):
            check.toggled.connect(self._mark_composition_changed)
        self._sync_controls()
        self.resize(1050, self.minimumSizeHint().height())

    def _build_ui(self) -> None:
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addWidget(self._source_group())
        workspace = QHBoxLayout()
        workspace.addWidget(self._analysis_group(), 1)
        workspace.addWidget(self._composition_group(), 1)
        layout.addLayout(workspace)
        self.segment_summary = QLabel("No source segments analyzed.")
        layout.addWidget(self.segment_summary)
        self.status = QLabel("Choose an audio file to begin.")
        layout.addWidget(self.status)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)
        self.setCentralWidget(central)

    def _source_group(self) -> QGroupBox:
        group = QGroupBox("Audio")
        form = QFormLayout(group)
        self.source_input = QLineEdit()
        self.source_input.setPlaceholderText("Source audio file")
        self.source_input.textChanged.connect(self._sync_controls)
        source_button = QPushButton("Browse…")
        source_button.clicked.connect(lambda: self._choose_audio(self.source_input))
        source_row = QHBoxLayout()
        source_row.addWidget(self.source_input, 1)
        source_row.addWidget(source_button)
        form.addRow("Source:", source_row)

        return group

    def _analysis_group(self) -> QGroupBox:
        group = QGroupBox("Segmentation and features")
        outer = QHBoxLayout(group)
        settings = QFormLayout()
        self.method_combo = QComboBox()
        self.method_combo.addItems(SEGMENTATION_METHODS)
        self.method_combo.currentTextChanged.connect(self._sync_controls)
        self.sensitivity = QSlider(Qt.Horizontal)
        self.sensitivity.setRange(0, 100)
        self.sensitivity.setValue(50)
        self.sensitivity_spin = QSpinBox()
        self.sensitivity_spin.setAccessibleName("Detection sensitivity")
        self.sensitivity_spin.setRange(0, 100)
        self.sensitivity_spin.setValue(self.sensitivity.value())
        self.sensitivity.valueChanged.connect(self.sensitivity_spin.setValue)
        self.sensitivity_spin.valueChanged.connect(self.sensitivity.setValue)
        sensitivity_row = QHBoxLayout()
        sensitivity_row.addWidget(self.sensitivity, 1)
        sensitivity_row.addWidget(self.sensitivity_spin)
        self.min_duration = QSpinBox()
        self.min_duration.setRange(10, 10_000)
        self.min_duration.setSingleStep(10)
        self.min_duration.setValue(80)
        self.min_duration.setSuffix(" ms")
        self.fixed_duration = QSpinBox()
        self.fixed_duration.setRange(50, 30_000)
        self.fixed_duration.setSingleStep(50)
        self.fixed_duration.setValue(500)
        self.fixed_duration.setSuffix(" ms")
        self.max_duration = QSpinBox()
        self.max_duration.setRange(50, 30_000)
        self.max_duration.setSingleStep(50)
        self.max_duration.setValue(1000)
        self.max_duration.setSuffix(" ms")
        settings.addRow("Method:", self.method_combo)
        settings.addRow("Detection sensitivity:", sensitivity_row)
        settings.addRow("Minimum length:", self.min_duration)
        settings.addRow("Fixed length:", self.fixed_duration)
        settings.addRow("Maximum length:", self.max_duration)
        outer.addLayout(settings, 1)

        feature_layout = QVBoxLayout()
        self.feature_checks: list[QCheckBox] = []
        for index, name in enumerate(FEATURE_NAMES):
            check = QCheckBox(name)
            check.setChecked(index in (0, 2, 4, 6, 7))
            check.setToolTip(FEATURE_DESCRIPTIONS[name])
            self.feature_checks.append(check)
            feature_layout.addWidget(check)
        self.analyze_button = QPushButton("Analyze")
        self.analyze_button.clicked.connect(self._start_analysis)
        feature_layout.addStretch()
        feature_layout.addWidget(self.analyze_button)
        outer.addLayout(feature_layout, 1)
        return group

    def _composition_group(self) -> QGroupBox:
        group = QGroupBox("Recomposition")
        outer = QHBoxLayout(group)
        form = QFormLayout()
        self.algorithm_combo = QComboBox()
        for identifier, label in ALGORITHM_LABELS.items():
            self.algorithm_combo.addItem(label, identifier)
            self.algorithm_combo.setItemData(
                self.algorithm_combo.count() - 1, ALGORITHM_DESCRIPTIONS[identifier], Qt.ToolTipRole
            )
        self.algorithm_combo.currentTextChanged.connect(self._sync_controls)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2_147_483_647)
        self.random_seed_button = QPushButton("Randomize")
        self.random_seed_button.clicked.connect(self._select_random_seed)
        seed_row = QHBoxLayout()
        seed_row.addWidget(self.seed_spin, 1)
        seed_row.addWidget(self.random_seed_button)
        self.cluster_controls = QWidget()
        self.cluster_controls.setToolTip(
            "The seed chooses one cluster count within this inclusive range for each render."
        )
        cluster_layout = QHBoxLayout(self.cluster_controls)
        cluster_layout.setContentsMargins(0, 0, 0, 0)
        self.cluster_min_spin = QSpinBox()
        self.cluster_max_spin = QSpinBox()
        self.cluster_min_spin.setAccessibleName("Minimum clusters")
        self.cluster_max_spin.setAccessibleName("Maximum clusters")
        for spin in (self.cluster_min_spin, self.cluster_max_spin):
            spin.setRange(2, 32)
        self.cluster_min_spin.setValue(6)
        self.cluster_max_spin.setValue(10)
        self.cluster_min_spin.valueChanged.connect(self._cluster_min_changed)
        self.cluster_max_spin.valueChanged.connect(self._cluster_max_changed)
        cluster_layout.addWidget(QLabel("Min:"))
        cluster_layout.addWidget(self.cluster_min_spin)
        cluster_layout.addWidget(QLabel("Max:"))
        cluster_layout.addWidget(self.cluster_max_spin)
        self.crossfade_spin = QSpinBox()
        self.crossfade_spin.setRange(0, 2000)
        self.crossfade_spin.setSingleStep(1)
        self.crossfade_spin.setValue(40)
        self.crossfade_spin.setSuffix(" ms")
        self.target_duration_input = QLineEdit()
        self.target_duration_input.setPlaceholderText("Full composition, or m:ss (e.g. 2:30)")
        self.target_duration_input.setToolTip(
            "Leave blank for the natural length (approximately the target file length for "
            "Target Audio Imitation). "
            "Otherwise enter minutes:seconds, such as 2:30."
        )
        self.sort_feature_combo = QComboBox()
        self.reverse_check = QCheckBox("Reverse sort direction")
        self.limit_rms_check = QCheckBox("Limit loudness jumps")
        self.limit_rms_check.setToolTip(
            "Limit consecutive segments to a 6 dB RMS difference. Requires RMS energy "
            "analysis; if no different segment is compatible, the current segment repeats."
        )
        self.target_group = QGroupBox("Target audio")
        target_layout = QHBoxLayout(self.target_group)
        self.target_input = QLineEdit()
        self.target_input.setPlaceholderText("Choose an audio file to match")
        self.target_input.textChanged.connect(self._target_input_changed)
        target_button = QPushButton("Browse…")
        target_button.clicked.connect(lambda: self._choose_audio(self.target_input))
        self.analyze_target_button = QPushButton("Analyze target")
        self.analyze_target_button.clicked.connect(self._start_target_analysis)
        target_layout.addWidget(self.target_input, 1)
        target_layout.addWidget(target_button)
        target_layout.addWidget(self.analyze_target_button)
        self.render_button = RenderButton()
        self.render_button.clicked.connect(self._start_render)
        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self._toggle_playback)
        self.download_button = QPushButton("Download WAV file")
        self.download_button.clicked.connect(self._download_render)
        render_actions = QHBoxLayout()
        render_actions.addWidget(self.render_button, 1)
        render_actions.addWidget(self.play_button)
        render_actions.addWidget(self.download_button)
        form.addRow("Method:", self.algorithm_combo)
        form.addRow(self.target_group)
        form.addRow("Seed:", seed_row)
        form.addRow("Clusters:", self.cluster_controls)
        form.addRow("Sort by:", self.sort_feature_combo)
        form.addRow("Crossfade:", self.crossfade_spin)
        form.addRow("Target length:", self.target_duration_input)
        form.addRow("", self.reverse_check)
        form.addRow("", self.limit_rms_check)
        form.addRow(render_actions)
        outer.addLayout(form, 1)

        feature_group = QGroupBox("Features used for recomposition")
        feature_layout = QVBoxLayout(feature_group)
        self.composition_feature_checks: list[QCheckBox] = []
        for name in FEATURE_NAMES:
            check = QCheckBox(name)
            check.setToolTip(FEATURE_DESCRIPTIONS[name])
            check.setChecked(False)
            check.setEnabled(False)
            check.toggled.connect(self._sync_sort_features)
            self.composition_feature_checks.append(check)
            feature_layout.addWidget(check)
        feature_layout.addStretch()
        outer.addWidget(feature_group, 1)
        return group

    def _choose_audio(self, field: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose audio",
            str(Path.home()),
            "Audio files (*.wav *.mp3 *.flac *.ogg *.m4a *.aiff *.aif);;All files (*)",
        )
        if path:
            field.setText(path)

    def _selected_features(self) -> list[str]:
        return [check.text() for check in self.feature_checks if check.isChecked()]

    def _selected_composition_features(self) -> list[str]:
        return [
            check.text() for check in self.composition_feature_checks if check.isChecked()
        ]

    @Slot(str)
    def _sync_controls(self, _text: str | None = None) -> None:
        algorithm = self.algorithm_combo.currentData()
        self.algorithm_combo.setToolTip(self.algorithm_combo.currentData(Qt.ToolTipRole))
        self.analyze_button.setEnabled(bool(self.source_input.text().strip()) and not self._busy)
        is_fixed = self.method_combo.currentText() == "Fixed duration"
        is_subphrase = self.method_combo.currentText() == "Speech subphrases"
        self.fixed_duration.setEnabled(is_fixed)
        self.sensitivity.setEnabled(not is_fixed)
        self.sensitivity_spin.setEnabled(not is_fixed)
        self.min_duration.setToolTip(
            "Controls the shortest permitted segment." if is_subphrase else ""
        )
        self.reverse_check.setEnabled(algorithm == "Feature sort")
        rms_available = bool(self.segments) and all(
            "RMS energy" in segment.features for segment in self.segments
        )
        if not rms_available:
            self.limit_rms_check.setChecked(False)
        self.limit_rms_check.setEnabled(rms_available and not self._busy)
        self.sort_feature_combo.setEnabled(algorithm == "Feature sort")
        cluster_algorithms = {"Markov transition", "Cluster then shuffle"}
        self.cluster_controls.setEnabled(algorithm in cluster_algorithms)
        target_needed = algorithm in TARGET_REQUIRED_ALGORITHMS
        target_algorithm = algorithm in TARGET_ALGORITHMS
        self.target_group.setVisible(target_algorithm)
        self.analyze_target_button.setEnabled(
            bool(self.segments) and target_algorithm and not self._busy
        )
        self.target_input.setStyleSheet(
            "border: 1px solid #b44;" if target_needed and not self.target_input.text() else ""
        )
        self.render_button.setEnabled(
            bool(self.segments)
            and not self._busy
            and self._last_rendered_revision != self._composition_revision
        )
        self.play_button.setEnabled(self.rendered_path is not None and not self._busy)
        self.download_button.setEnabled(self.rendered_path is not None and not self._busy)

    def _set_busy(self, busy: bool, message: str) -> None:
        if busy == self._busy:
            self.status.setText(message)
            return
        self._busy = busy
        self._sync_controls()
        if busy:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            self.progress_bar.show()
        else:
            QApplication.restoreOverrideCursor()
            self.progress_bar.hide()
        self.status.setText(message)

    def _start_analysis(self) -> None:
        source = Path(self.source_input.text()).expanduser()
        if not source.is_file():
            self._show_error("Choose a valid source audio file first.")
            return
        features = self._selected_features()
        if not features:
            self._show_error("Select at least one acoustic feature.")
            return
        worker = AnalysisWorker(
            source,
            features,
            self.method_combo.currentText(),
            self.sensitivity.value() / 100,
            self.min_duration.value() / 1000,
            self.fixed_duration.value() / 1000,
            self.max_duration.value() / 1000,
            None,
        )
        self._track_worker(worker)
        worker.signals.started.connect(lambda message: self.status.setText(message))
        source_revision = self._source_revision
        worker.signals.finished.connect(
            lambda result: self._source_analysis_finished(result, source_revision)
        )
        worker.signals.failed.connect(self._operation_failed)
        self._set_busy(True, "Starting analysis…")
        self.pool.start(worker)

    def _source_analysis_finished(self, result: object, source_revision: int) -> None:
        if source_revision != self._source_revision:
            self._set_busy(False, "Source changed during analysis; analyze it again.")
            return
        self._analysis_finished(result)

    @Slot(object)
    def _analysis_finished(self, result: object) -> None:
        segments, target_segments = result
        self.segments = segments
        self.target_segments = target_segments
        self._mark_composition_changed()
        durations = [segment.duration * 1000 for segment in segments]
        self.segment_summary.setText(
            f"Source segments: {len(segments)} · "
            f"Shortest: {min(durations):.3f} ms · Longest: {max(durations):.3f} ms"
        )
        available = set(segments[0].features)
        for check in self.composition_feature_checks:
            is_available = check.text() in available
            check.setEnabled(is_available)
            check.setChecked(is_available)
        self._sync_sort_features()
        self._set_busy(False, f"Ready: {len(segments)} source segments analyzed.")
        self._sync_controls()

    def _start_render(self) -> None:
        algorithm = self.algorithm_combo.currentData()
        features = self._selected_composition_features()
        if not features:
            self._show_error("Select at least one analyzed feature for recomposition.")
            return
        if algorithm == "Feature sort":
            sort_feature = self.sort_feature_combo.currentText()
            features = [sort_feature] + [name for name in features if name != sort_feature]
        if algorithm in TARGET_REQUIRED_ALGORITHMS and self.target_segments is None:
            self._show_error("Analyze a target audio file to use Target Audio Imitation.")
            return
        try:
            target_duration = parse_duration(
                self.target_duration_input.text()
            )
        except ValueError as error:
            self._show_error(str(error))
            return
        self._stop_playback()
        output = self._new_temporary_render_path()
        self.rendered_path = None
        self._sync_controls()
        worker = RenderWorker(
            self.segments,
            self.target_segments,
            features,
            algorithm,
            output,
            self.seed_spin.value(),
            self.reverse_check.isChecked(),
            self.crossfade_spin.value(),
            (self.cluster_min_spin.value(), self.cluster_max_spin.value()),
            target_duration,
            self.limit_rms_check.isChecked(),
        )
        self._track_worker(worker)
        worker.signals.started.connect(lambda message: self.status.setText(message))
        worker.signals.finished.connect(self._render_finished)
        worker.signals.failed.connect(self._operation_failed)
        self._render_revision = self._composition_revision
        self._set_busy(True, "Starting render…")
        self.pool.start(worker)

    @Slot(object)
    def _render_finished(self, result: object) -> None:
        composition, output = result
        self.rendered_path = output
        self._has_rendered = True
        self._last_rendered_revision = (
            self._composition_revision if self._render_revision is None else self._render_revision
        )
        if self._render_revision is None or self._render_revision == self._composition_revision:
            self.render_button.setText("Render composition")
            self.render_button.set_accented(False)
        else:
            self.render_button.setText("Re-render composition")
            self.render_button.set_accented(True)
        self._render_revision = None
        self.player.setSource(QUrl.fromLocalFile(str(output)))
        self._set_busy(
            False,
            f"Rendered {composition.duration:.2f}s with {len(composition.segments)} "
            "segments. Preview it or download the WAV file.",
        )
        self._sync_controls()

    @Slot(str)
    def _operation_failed(self, message: str) -> None:
        self._set_busy(False, "Operation failed.")
        self._show_error(message)

    def _start_target_analysis(self) -> None:
        target = Path(self.target_input.text()).expanduser()
        if not target.is_file():
            self._show_error("Choose a valid target audio file first.")
            return
        if not self.segments:
            self._show_error("Analyze the source audio before the target.")
            return
        features = list(self.segments[0].features)
        worker = TargetAnalysisWorker(
            target,
            features,
            self.method_combo.currentText(),
            self.sensitivity.value() / 100,
            self.min_duration.value() / 1000,
            self.fixed_duration.value() / 1000,
            self.max_duration.value() / 1000,
        )
        self._track_worker(worker)
        worker.signals.started.connect(lambda message: self.status.setText(message))
        source_revision = self._source_revision
        target_revision = self._target_revision
        worker.signals.finished.connect(
            lambda result: self._checked_target_analysis_finished(
                result, source_revision, target_revision
            )
        )
        worker.signals.failed.connect(self._operation_failed)
        self._set_busy(True, "Starting target analysis…")
        self.pool.start(worker)

    def _checked_target_analysis_finished(
        self, result: object, source_revision: int, target_revision: int
    ) -> None:
        if source_revision != self._source_revision or target_revision != self._target_revision:
            self._set_busy(False, "Audio changed during analysis; analyze the target again.")
            return
        self._target_analysis_finished(result)

    @Slot(object)
    def _target_analysis_finished(self, segments: object) -> None:
        self.target_segments = segments
        self._mark_composition_changed()
        self._set_busy(
            False,
            f"Target ready: {len(self.target_segments)} segments analyzed.",
        )
        self._sync_controls()

    def _show_error(self, message: str) -> None:
        QMessageBox.critical(self, "Starling Composer", message)

    def _new_temporary_render_path(self) -> Path:
        if self._temp_directory is not None:
            self._temp_directory.cleanup()
        self._temp_directory = tempfile.TemporaryDirectory(prefix="starlingcomposer-")
        return Path(self._temp_directory.name) / "composition.wav"

    @Slot()
    def _toggle_playback(self) -> None:
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self._stop_playback()
        elif self.rendered_path and self.rendered_path.is_file():
            self.player.play()

    @Slot(QMediaPlayer.PlaybackState)
    def _playback_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        self.play_button.setText("Stop" if state == QMediaPlayer.PlayingState else "Play")

    def _stop_playback(self) -> None:
        if self.player.playbackState() != QMediaPlayer.StoppedState:
            self.player.stop()

    @Slot()
    def _download_render(self) -> None:
        if not self.rendered_path or not self.rendered_path.is_file():
            self._show_error("Render a composition before downloading it.")
            return
        source_path = (
            Path(self.source_input.text())
            if self.source_input.text()
            else Path.cwd() / "composition.wav"
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Download WAV file",
            str(source_path.with_name("composition.wav")),
            "WAV audio (*.wav)",
        )
        if not path:
            return
        destination = Path(path)
        if destination.suffix.lower() != ".wav":
            destination = destination.with_suffix(".wav")
        shutil.copyfile(self.rendered_path, destination)
        self.status.setText(f"Saved WAV file to {destination}.")

    def closeEvent(self, event) -> None:
        self._stop_playback()
        if self._busy:
            QApplication.restoreOverrideCursor()
            self._busy = False
        if self._temp_directory is not None:
            self._temp_directory.cleanup()
        super().closeEvent(event)

    @Slot()
    def _sync_sort_features(self) -> None:
        selected = self._selected_composition_features()
        previous = self.sort_feature_combo.currentText()
        self.sort_feature_combo.blockSignals(True)
        self.sort_feature_combo.clear()
        self.sort_feature_combo.addItems(selected)
        if previous in selected:
            self.sort_feature_combo.setCurrentText(previous)
        self.sort_feature_combo.blockSignals(False)

    @Slot()
    def _select_random_seed(self) -> None:
        self.seed_spin.setValue(secrets.randbelow(self.seed_spin.maximum() + 1))

    @Slot(int)
    def _cluster_min_changed(self, value: int) -> None:
        if value > self.cluster_max_spin.value():
            self.cluster_max_spin.setValue(value)

    @Slot(int)
    def _cluster_max_changed(self, value: int) -> None:
        if value < self.cluster_min_spin.value():
            self.cluster_min_spin.setValue(value)

    @Slot(str)
    def _target_input_changed(self, _text: str) -> None:
        self._target_revision += 1
        self.target_segments = None
        self._sync_controls()

    @Slot(str)
    def _source_input_changed(self, _text: str) -> None:
        self._source_revision += 1
        self.segments = []
        self.target_segments = None
        self.segment_summary.setText("No source segments analyzed.")
        self._mark_composition_changed()
        self._sync_controls()

    def _mark_composition_changed(self, *_args: object) -> None:
        self._composition_revision += 1
        if self._has_rendered:
            self.render_button.setText("Re-render composition")
            self.render_button.set_accented(True)
        self._sync_controls()

    def _track_worker(self, worker: QRunnable) -> None:
        self._workers.add(worker)
        worker.signals.finished.connect(lambda _result: self._workers.discard(worker))
        worker.signals.failed.connect(lambda _message: self._workers.discard(worker))


def parse_duration(value: str) -> float | None:
    text = value.strip()
    if not text:
        return None
    match = re.fullmatch(r"(?:(\d+):)?(\d{1,2})(?:\.(\d+))?", text)
    if not match:
        raise ValueError("Target length must be entered as m:ss, for example 2:30.")
    minutes = int(match.group(1) or 0)
    seconds = int(match.group(2))
    fraction = float(f"0.{match.group(3)}") if match.group(3) else 0.0
    if seconds >= 60 and match.group(1) is not None:
        raise ValueError("Seconds in a target length must be between 00 and 59.")
    duration = minutes * 60 + seconds + fraction
    if duration <= 0:
        raise ValueError("Target length must be greater than zero.")
    return duration
