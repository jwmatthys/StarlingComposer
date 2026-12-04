import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

svg = Path(__file__).resolve().parent / "starlingcomposer.svg"
renderer = QSvgRenderer(str(svg))
if not renderer.isValid():
    raise RuntimeError(f"Could not load icon SVG: {svg}")

with tempfile.TemporaryDirectory(prefix="starling-icon-") as temp:
    iconset = Path(temp) / "starlingcomposer.iconset"
    iconset.mkdir()
    for size in (16, 32, 128, 256, 512):
        for scale in (1, 2):
            pixels = size * scale
            image = QImage(pixels, pixels, QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            renderer.render(painter, QRectF(0, 0, pixels, pixels))
            painter.end()
            suffix = "@2x" if scale == 2 else ""
            png = iconset / f"icon_{size}x{size}{suffix}.png"
            if not image.save(str(png)):
                raise RuntimeError(f"Could not save icon image: {png}")
    subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", sys.argv[1]], check=True)
