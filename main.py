import os
import sys
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QFileDialog,
    QVBoxLayout, QMessageBox, QHBoxLayout, QSizePolicy
)
from PyQt5.QtGui import QPixmap, QImage, QFont, QPalette, QColor, QImageReader
from PyQt5.QtCore import Qt, QTimer, QThread
from detector import detect_leaves

class LoadingScreen(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setStyleSheet("background-color: #202020; border-radius: 15px;")
        self.setFixedSize(400, 300)

        self.layout = QVBoxLayout()
        self.layout.setContentsMargins(20, 30, 20, 30)
        self.layout.setSpacing(20)
        self.layout.setAlignment(Qt.AlignCenter)
        self.setLayout(self.layout)

        self.icon_label = QLabel("\U0001F343")
        self.icon_label.setFixedSize(120, 120)
        self.icon_label.setAlignment(Qt.AlignCenter)
        self.icon_label.setFont(QFont("Arial", 72))
        self.icon_label.setStyleSheet("color: #55bb55;")
        self.layout.addWidget(self.icon_label)

        self.logo_label = QLabel("Leaf Counter")
        self.logo_label.setFont(QFont("Arial", 26, QFont.Bold))
        self.logo_label.setStyleSheet("color: white;")
        self.logo_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.logo_label)

        self.loading_label = QLabel("Loading")
        self.loading_label.setFont(QFont("Arial", 16))
        self.loading_label.setStyleSheet("color: white;")
        self.loading_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.loading_label)

        self.dot_count = 0
        self.timer = QTimer()
        self.timer.timeout.connect(self.animate_dots)
        self.timer.start(500)

    def animate_dots(self):
        self.dot_count = (self.dot_count + 1) % 4
        dots = '.' * self.dot_count
        self.loading_label.setText(f"Loading{dots}")

    def center_on_screen(self):
        screen = QApplication.primaryScreen()
        geo = screen.geometry()
        x = (geo.width() - self.width()) // 2
        y = (geo.height() - self.height()) // 2
        self.move(x, y)

class InferenceJob(QThread):
    """Qt objects stay on the GUI thread. Read the outcome only after finished."""

    def __init__(self, parent, detect, path, revision):
        super().__init__(parent)
        self.detect = detect
        self.path = path
        self.revision = revision
        self.outcome = None
        self.error = None

    def run(self):
        try:
            self.outcome = self.detect(self.path)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class LeafCounterApp(QWidget):
    def __init__(self, detect=detect_leaves):
        super().__init__()
        self.setWindowTitle("Leaf Segmentation Model")
        self.setGeometry(100, 100, 820, 680)
        self.setAcceptDrops(True)
        self.image_path = None
        self.result_img = None
        self.original = self.overlay = self.job = None
        self.revision = 0
        self.closing = False
        self.detect = detect
        self.setup_ui()
        self.apply_dark_theme()

    def setup_ui(self):
        self.toolbar = QLabel("Leaf Segmentation")
        self.toolbar.setFixedHeight(40)
        self.toolbar.setAlignment(Qt.AlignCenter)
        self.toolbar.setStyleSheet("background-color: black; color: #55bb55; font: bold 18px 'Arial';")

        self.image_label = QLabel("Upload or drag & drop an image to begin.", self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.image_label.setMinimumSize(200, 140)
        self.image_label.setStyleSheet("border: 2px solid #555; background-color: #222; color: #aaa; border-radius: 10px;")

        self.upload_button = self.create_button("&Open image", self.upload_image)
        self.count_button = self.create_button("&Count leaves", self.count_leaves)
        self.compare_button = self.create_button("O&riginal", self.refresh_preview)
        self.compare_button.setCheckable(True)
        self.save_button = self.create_button("&Save overlay", self.save_image)
        self.status = QLabel("Open or drop a PNG or JPEG to begin.")
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        self.status.setAlignment(Qt.AlignCenter)
        for button in (self.count_button, self.save_button, self.compare_button):
            button.setEnabled(False)
        for button, shortcut in ((self.upload_button, "Ctrl+O"), (self.count_button, "Ctrl+Return"),
                                 (self.compare_button, "Ctrl+R"), (self.save_button, "Ctrl+S")):
            button.setShortcut(shortcut)
            button.setToolTip(shortcut)

        button_layout = QHBoxLayout()
        button_layout.setSpacing(6)
        button_layout.addStretch()
        button_layout.addWidget(self.upload_button)
        button_layout.addWidget(self.count_button)
        button_layout.addWidget(self.compare_button)
        button_layout.addWidget(self.save_button)
        button_layout.addStretch()

        self.count_label = QLabel("Leaf Count: N/A")
        self.pixel_label = QLabel("Total Leaf Pixels: N/A")
        self.image_size_label = QLabel("Image Size: N/A")

        for label in (self.count_label, self.pixel_label, self.image_size_label):
            label.setFont(QFont("Arial", 14, QFont.Bold))
            label.setStyleSheet("color: #f9d342; margin-top: 6px;")
            label.setAlignment(Qt.AlignCenter)

        main_layout = QVBoxLayout()
        main_layout.addWidget(self.toolbar)
        main_layout.addSpacing(8)
        main_layout.addWidget(self.image_label, 1)
        main_layout.addWidget(self.status)
        main_layout.addSpacing(12)
        main_layout.addLayout(button_layout)
        main_layout.addWidget(self.count_label)
        main_layout.addWidget(self.pixel_label)
        main_layout.addWidget(self.image_size_label)


        self.setLayout(main_layout)

    def create_button(self, text, slot):
        button = QPushButton(text)
        button.setStyleSheet("""
            QPushButton {
                background-color: #383838;
                color: white;
                border: none;
                border-radius: 6px;
                padding: 10px 8px;
                font-size: 14px;
                font-weight: 600;
                min-width: 76px;
            }
            QPushButton:focus { border: 2px solid #a7eeca; }
            QPushButton:checked { background-color: #17664c; }
            QPushButton:hover {
                background-color: #55bb55;
            }
            QPushButton:pressed {
                background-color: #3d8b3d;
            }
            QPushButton:disabled {
                background-color: #555;
                color: #999;
            }
        """)
        button.clicked.connect(slot)
        button.setCursor(Qt.PointingHandCursor)
        return button

    def apply_dark_theme(self):
        dark_palette = QPalette()
        dark_palette.setColor(QPalette.Window, QColor(30, 30, 30))
        dark_palette.setColor(QPalette.WindowText, Qt.white)
        dark_palette.setColor(QPalette.Base, QColor(40, 40, 40))
        dark_palette.setColor(QPalette.AlternateBase, QColor(60, 60, 60))
        dark_palette.setColor(QPalette.ToolTipBase, Qt.white)
        dark_palette.setColor(QPalette.ToolTipText, Qt.white)
        dark_palette.setColor(QPalette.Text, Qt.white)
        dark_palette.setColor(QPalette.Button, QColor(40, 40, 40))
        dark_palette.setColor(QPalette.ButtonText, Qt.white)
        dark_palette.setColor(QPalette.Highlight, QColor(85, 187, 85))
        dark_palette.setColor(QPalette.HighlightedText, Qt.black)

        app = QApplication.instance()
        app.setPalette(dark_palette)
        app.setStyle("Fusion")

    def upload_image(self):
        file, _ = QFileDialog.getOpenFileName(self, "Select Image", "", "Images (*.png *.jpg *.jpeg)")
        if file:
            self.load_image(file)

    def reset_results(self):
        self.result_img = None
        self.overlay = None
        self.compare_button.setChecked(False)
        self.compare_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.count_label.setText("Leaf count —")
        self.pixel_label.setText("Visible area —")
        self.image_size_label.setText("Image size —")
        self.refresh_preview()

    def load_image(self, file):
        if self.closing:
            return
        reader = QImageReader(file)
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            self.status.setText("Unable to open this image. Previous selection retained.")
            return
        self.revision += 1
        self.image_path = file
        self.original = QPixmap.fromImage(image)
        self.reset_results()
        self.count_button.setText("&Count leaves")
        self.count_button.setEnabled(self.job is None)
        self.status.setText("Finishing previous image…" if self.job else "Ready to count.")

    def refresh_preview(self):
        if self.original is None:
            return
        original = self.compare_button.isChecked() or self.overlay is None
        picture = self.original if original else self.overlay
        self.image_label.setPixmap(picture.scaled(
            self.image_label.contentsRect().size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.image_label.setAccessibleName("Original photograph" if original else "Segmentation overlay")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "image_label"):
            self.refresh_preview()

    def count_leaves(self):
        if not self.image_path or self.job or self.closing:
            return
        self.reset_results()
        self.status.setText("Counting leaves… The first run loads the model.")
        self.count_button.setEnabled(False)
        self.job = InferenceJob(self, self.detect, self.image_path, self.revision)
        self.job.finished.connect(self.finish_job)
        self.job.start()

    def finish_job(self):
        job = self.job
        job.wait()
        self.job = None
        job.deleteLater()
        if self.closing:
            self.close()
            return
        self.count_button.setEnabled(True)
        if job.revision != self.revision:
            self.status.setText("Ready to count the new selection.")
            return
        try:
            if job.error:
                raise RuntimeError(job.error)
            img, count, pixels, (w, h) = job.outcome
            if (min(w, h) < 1 or img.shape != (h, w, 3) or count < 0
                    or not 0 <= pixels <= w * h):
                raise ValueError("Invalid detector output")
            self.overlay = QPixmap.fromImage(self.convert_cv_qt(img))
        except Exception as exc:
            self.status.setText(f"Detection failed. {exc}")
            self.count_button.setText("&Retry")
            return
        self.result_img = img
        self.count_button.setText("&Count leaves")
        self.count_label.setText(f"Leaf count: {count}")
        self.pixel_label.setText(f"Visible area: {pixels:,} pixels ({100 * pixels / (w*h):.2f}%)")
        self.image_size_label.setText(f"Image size: {w} × {h} ({w*h:,} pixels)")
        self.compare_button.setEnabled(True)
        self.save_button.setEnabled(True)
        self.refresh_preview()
        self.status.setText("Overlay ready. Toggle Original to compare." if count else "No leaves detected.")

    def closeEvent(self, event):
        if self.job is not None:
            self.closing = True
            self.setEnabled(False)
            self.status.setText("Closing after inference finishes…")
            event.ignore()
            return
        event.accept()

    def save_image(self):
        if self.overlay is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save overlay", "", "PNG Files (*.png);;JPEG Files (*.jpg *.jpeg)")
        if path:
            if os.path.realpath(path) == os.path.realpath(self.image_path):
                self.status.setText("Choose a different filename to preserve the original.")
            elif not path.lower().endswith((".png", ".jpg", ".jpeg")) or not self.overlay.save(path):
                self.status.setText("Save failed. Check the extension and folder permissions.")
            else:
                self.status.setText("Full-resolution overlay saved.")

    @staticmethod
    def convert_cv_qt(img):
        rgb = img[:, :, ::-1].copy()
        h, w, _ = rgb.shape
        return QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and urls[0].toLocalFile().lower().endswith(('.png', '.jpg', '.jpeg')):
                event.acceptProposedAction()
            else:
                event.ignore()
        else:
            event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            local_file = urls[0].toLocalFile()
            if local_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                self.load_image(local_file)
                event.acceptProposedAction()
            else:
                QMessageBox.warning(self, "Invalid File", "Please drop a valid image file (.png, .jpg, .jpeg).")

if __name__ == "__main__":
    app = QApplication(sys.argv)

    splash = LoadingScreen()
    splash.center_on_screen()
    splash.show()

    window = LeafCounterApp()

    def show_main():
        splash.timer.stop()
        splash.hide()
        qr = window.frameGeometry()
        cp = app.primaryScreen().geometry().center()
        qr.moveCenter(cp)
        window.move(qr.topLeft())
        window.show()

    QTimer.singleShot(2000, show_main)

    sys.exit(app.exec_())
