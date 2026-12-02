import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QApplication

from .algorithms import ALGORITHMS
from .features import FEATURE_NAMES
from .pipeline import analyze, build_and_export
from .segmentation import SEGMENTATION_METHODS
from .ui.main_window import MainWindow


def run() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    app.processEvents()
    if not window.isVisible() or window.algorithm_combo.count() != len(ALGORITHMS):
        raise RuntimeError("The application window or recomposition methods were not loaded")
    window.close()

    with tempfile.TemporaryDirectory(prefix="starlingcomposer-smoke-") as directory:
        root = Path(directory)
        rate = 22050
        time = np.arange(rate * 2, dtype=np.float32) / rate
        samples = (0.25 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
        source = root / "source.wav"
        sf.write(source, samples, rate)
        for method in SEGMENTATION_METHODS:
            _, segments = analyze(source, list(FEATURE_NAMES), method, 0.5, 0.08, 0.5)
            if not segments:
                raise RuntimeError(f"No segments produced by {method}")
        composition, output = build_and_export(
            segments,
            list(FEATURE_NAMES),
            "Cluster then shuffle",
            root / "output.wav",
            seed=1,
            reverse=False,
            crossfade_ms=40,
            clusters=(2, 4),
        )
        rendered, _ = sf.read(output)
        if not composition.segments or rendered.size == 0:
            raise RuntimeError("The packaged application failed to render audio")
