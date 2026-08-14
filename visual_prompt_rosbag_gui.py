from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QProgressBar,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

import process_rosbag_yolo26 as common
import process_rosbag_yoloe_visual as visual_pipeline
from rosbag_yolo26_gui import VideoPreviewWidget, open_folder_in_explorer, qss


APP_TITLE = "K01 YOLOE Visual Prompt ROS2 GUI"


class QtLogHandler(logging.Handler):
    def __init__(self, signal: Signal) -> None:
        super().__init__()
        self.signal = signal

    def emit(self, record: logging.LogRecord) -> None:
        self.signal.emit(self.format(record))


class LogEmitter(QObject):
    message = Signal(str)


class ProcessingWorker(QThread):
    log = Signal(str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, args: object) -> None:
        super().__init__()
        self.args = args

    def run(self) -> None:
        emitter = LogEmitter()
        emitter.message.connect(self.log.emit)
        handler = QtLogHandler(emitter.message)
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logger = visual_pipeline.LOGGER
        old_handlers, old_level = list(logger.handlers), logger.level
        logger.handlers = [handler]
        logger.setLevel(logging.INFO)
        try:
            result = visual_pipeline.process_bags(self.args)
            if not result.output_dirs:
                details = "; ".join(f"{path}: {message}" for path, message in result.failures)
                raise RuntimeError(f"No rosbag completed successfully. {details}")
            self.completed.emit(
                {
                    "output_dirs": [str(path) for path in result.output_dirs],
                    "failures": [(str(path), message) for path, message in result.failures],
                }
            )
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
        finally:
            logger.handlers, logger.level = old_handlers, old_level


@dataclass
class RunConfig:
    bag_dirs: list[Path]
    annotations: Path
    reference_selection: Path
    output_dir: Path | None
    weights: str
    topic: str
    device: str | None
    imgsz: int
    conf: float | None
    fps: float
    max_frames: int
    verbose: bool = False


class VisualPromptRosbagWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1560, 920)
        self.worker: ProcessingWorker | None = None
        self.output_dirs: list[Path] = []

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)
        splitter.addWidget(self.build_left_panel())
        splitter.addWidget(self.build_right_panel())
        splitter.setSizes([600, 960])
        self.load_defaults()

    def build_left_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        settings = QGroupBox("Visual Prompt Batch Run")
        form = QFormLayout(settings)

        self.bag_list = QListWidget()
        self.bag_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.bag_list.setMinimumHeight(110)
        add_bag = QPushButton("Add Bag")
        add_bag.clicked.connect(self.add_bag)
        add_parent = QPushButton("Add Parent")
        add_parent.clicked.connect(self.add_parent)
        remove = QPushButton("Remove Selected")
        remove.clicked.connect(self.remove_selected)
        clear = QPushButton("Clear")
        clear.clicked.connect(self.bag_list.clear)
        bag_widget = QWidget()
        bag_layout = QVBoxLayout(bag_widget)
        bag_layout.setContentsMargins(0, 0, 0, 0)
        bag_layout.addWidget(self.bag_list)
        bag_buttons = QHBoxLayout()
        for button in (add_bag, add_parent, remove, clear):
            bag_buttons.addWidget(button)
        bag_layout.addLayout(bag_buttons)

        self.output_edit = QLineEdit()
        output_browse = QPushButton("Browse")
        output_browse.clicked.connect(self.browse_output)
        output_row = self.path_row(self.output_edit, output_browse)

        self.annotations_edit = QLineEdit()
        annotations_browse = QPushButton("Browse")
        annotations_browse.clicked.connect(self.browse_annotations)
        annotations_row = self.path_row(self.annotations_edit, annotations_browse)

        self.selection_edit = QLineEdit()
        selection_browse = QPushButton("Browse")
        selection_browse.clicked.connect(self.browse_selection)
        selection_row = self.path_row(self.selection_edit, selection_browse)

        self.model_combo = QComboBox()
        for label, weights in common.YOLOE_MODEL_PRESETS.items():
            self.model_combo.addItem(label, weights)
        self.topic_edit = QLineEdit()
        self.device_edit = QLineEdit()
        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(64, 4096)
        self.override_conf = QCheckBox("Override evaluated per-class confidence")
        self.override_conf.toggled.connect(self.sync_confidence)
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 1.0)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setDecimals(2)
        confidence_widget = QWidget()
        confidence_layout = QVBoxLayout(confidence_widget)
        confidence_layout.setContentsMargins(0, 0, 0, 0)
        confidence_layout.addWidget(self.override_conf)
        confidence_layout.addWidget(self.conf_spin)
        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(1.0, 240.0)
        self.max_frames_spin = QSpinBox()
        self.max_frames_spin.setRange(0, 1_000_000)
        self.max_frames_spin.setSpecialValueText("0 (Full bag)")
        self.max_frames_spin.setToolTip("0 processes every image in the rosbag; use a positive value only for a short test.")

        form.addRow("Rosbag queue", bag_widget)
        form.addRow("Output folder/root", output_row)
        form.addRow("Annotations", annotations_row)
        form.addRow("Reference evaluation", selection_row)
        form.addRow("Model", self.model_combo)
        form.addRow("Topic", self.topic_edit)
        form.addRow("Device", self.device_edit)
        form.addRow("Image size", self.imgsz_spin)
        form.addRow("Confidence", confidence_widget)
        form.addRow("Output FPS", self.fps_spin)
        form.addRow("Max frames", self.max_frames_spin)
        layout.addWidget(settings)

        notice = QLabel(
            "此工具只辨識 water dispenser 與 elevator door。兩類分開推論後合併，"
            "因此推論時間約為單次模型的兩倍；不使用 FP16。"
        )
        notice.setWordWrap(True)
        layout.addWidget(notice)

        action_row = QHBoxLayout()
        self.run_button = QPushButton("Run Visual Processing")
        self.run_button.setObjectName("primaryButton")
        self.run_button.clicked.connect(self.start_processing)
        open_output = QPushButton("Open Output Folder")
        open_output.clicked.connect(self.open_output_folder)
        action_row.addWidget(self.run_button)
        action_row.addWidget(open_output)
        layout.addLayout(action_row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        log_box = QGroupBox("Run Log")
        log_layout = QVBoxLayout(log_box)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        log_layout.addWidget(self.log_view)
        layout.addWidget(log_box, stretch=1)
        return panel

    def build_right_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        output_box = QGroupBox("Generated Visual Prompt Videos")
        output_layout = QVBoxLayout(output_box)
        self.output_list = QListWidget()
        self.output_list.itemSelectionChanged.connect(self.select_output)
        output_layout.addWidget(self.output_list)
        layout.addWidget(output_box, stretch=1)
        preview_box = QGroupBox("Preview")
        preview_layout = QVBoxLayout(preview_box)
        self.preview = VideoPreviewWidget()
        preview_layout.addWidget(self.preview)
        layout.addWidget(preview_box, stretch=2)
        return panel

    @staticmethod
    def path_row(edit: QLineEdit, button: QPushButton) -> QWidget:
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit)
        layout.addWidget(button)
        return widget

    def load_defaults(self) -> None:
        root = Path(__file__).resolve().parent
        self.annotations_edit.setText(str(root / "reference_photos" / "visual_prompts.json"))
        self.selection_edit.setText(str(root / "visual_prompt_profiles" / "reference_evaluation.json"))
        self.topic_edit.setText(common.DEFAULT_TOPIC)
        index = self.model_combo.findData("yoloe-26s-seg.pt")
        self.model_combo.setCurrentIndex(max(0, index))
        self.device_edit.setText("cuda:0")
        self.imgsz_spin.setValue(640)
        self.conf_spin.setValue(0.50)
        self.fps_spin.setValue(30.0)
        self.max_frames_spin.setValue(0)
        self.output_edit.setPlaceholderText("Optional; blank writes inside each bag")
        self.sync_confidence()

    def append_log(self, message: str) -> None:
        self.log_view.appendPlainText(message)

    @staticmethod
    def discover_bags(path: Path) -> list[Path]:
        path = path.expanduser().resolve()
        if (path / "metadata.yaml").is_file():
            return [path]
        return sorted({item.parent.resolve() for item in path.rglob("metadata.yaml")}) if path.is_dir() else []

    def add_paths(self, paths: list[Path]) -> int:
        existing = {self.bag_list.item(i).text() for i in range(self.bag_list.count())}
        added = 0
        for path in paths:
            for bag in self.discover_bags(path):
                value = str(bag)
                if value not in existing:
                    self.bag_list.addItem(value)
                    existing.add(value)
                    added += 1
        return added

    def add_bag(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select rosbag or parent folder")
        if folder:
            self.append_log(f"Added {self.add_paths([Path(folder)])} bag(s).")

    def add_parent(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select parent folder")
        if folder:
            self.append_log(f"Added {self.add_paths([Path(folder)])} bag(s) recursively.")

    def remove_selected(self) -> None:
        for item in self.bag_list.selectedItems():
            self.bag_list.takeItem(self.bag_list.row(item))

    def browse_output(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select output root")
        if folder:
            self.output_edit.setText(folder)

    def browse_annotations(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select visual_prompts.json", "", "JSON (*.json)")
        if path:
            self.annotations_edit.setText(path)

    def browse_selection(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select reference_evaluation.json", "", "JSON (*.json)")
        if path:
            self.selection_edit.setText(path)

    def sync_confidence(self) -> None:
        self.conf_spin.setEnabled(self.override_conf.isChecked())

    def build_config(self) -> RunConfig:
        output_text = self.output_edit.text().strip()
        return RunConfig(
            bag_dirs=[Path(self.bag_list.item(i).text()) for i in range(self.bag_list.count())],
            annotations=Path(self.annotations_edit.text().strip()).expanduser().resolve(),
            reference_selection=Path(self.selection_edit.text().strip()).expanduser().resolve(),
            output_dir=Path(output_text).expanduser().resolve() if output_text else None,
            weights=str(self.model_combo.currentData()),
            topic=self.topic_edit.text().strip(),
            device=common.normalize_device_text(self.device_edit.text()),
            imgsz=self.imgsz_spin.value(),
            conf=self.conf_spin.value() if self.override_conf.isChecked() else None,
            fps=self.fps_spin.value(),
            max_frames=self.max_frames_spin.value(),
        )

    @staticmethod
    def validate_config(config: RunConfig) -> None:
        if not config.bag_dirs:
            raise ValueError("Add at least one rosbag folder.")
        if not config.annotations.is_file():
            raise FileNotFoundError(f"Annotations not found: {config.annotations}")
        if not config.reference_selection.is_file():
            raise FileNotFoundError(f"Reference evaluation not found: {config.reference_selection}")

    def start_processing(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        try:
            config = self.build_config()
            self.validate_config(config)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Invalid input", str(exc))
            return
        args = type("Args", (), {})()
        for key, value in config.__dict__.items():
            setattr(args, key, value)
        self.progress.setRange(0, 0)
        self.run_button.setEnabled(False)
        self.output_list.clear()
        self.append_log(f"Starting Visual Prompt batch: {len(config.bag_dirs)} bag(s)")
        self.worker = ProcessingWorker(args)
        self.worker.log.connect(self.append_log)
        self.worker.failed.connect(self.processing_failed)
        self.worker.completed.connect(self.processing_completed)
        self.worker.start()

    @Slot(str)
    def processing_failed(self, message: str) -> None:
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.run_button.setEnabled(True)
        self.append_log(f"ERROR {message}")
        QMessageBox.critical(self, "Visual Prompt processing failed", message)

    @Slot(object)
    def processing_completed(self, payload: object) -> None:
        result = dict(payload)
        self.output_dirs = [Path(path) for path in result.get("output_dirs", [])]
        failures = result.get("failures", [])
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        self.run_button.setEnabled(True)
        self.append_log(f"Finished: {len(self.output_dirs)} succeeded, {len(failures)} failed")
        for path, message in failures:
            self.append_log(f"ERROR {path} | {message}")
        self.refresh_outputs()

    def refresh_outputs(self) -> None:
        self.output_list.clear()
        for folder in self.output_dirs:
            for filename in ("detection.mp4", "segmentation.mp4"):
                path = folder / filename
                if path.is_file():
                    item = QListWidgetItem(f"{folder.name} / {filename}")
                    item.setData(Qt.ItemDataRole.UserRole, str(path))
                    self.output_list.addItem(item)
        if self.output_list.count():
            self.output_list.setCurrentRow(0)

    def select_output(self) -> None:
        selected = self.output_list.selectedItems()
        if selected:
            self.preview.load_video(Path(selected[0].data(Qt.ItemDataRole.UserRole)))

    def open_output_folder(self) -> None:
        if self.output_dirs:
            folder = self.output_dirs[0]
        elif self.output_edit.text().strip():
            folder = Path(self.output_edit.text().strip()).expanduser().resolve()
        else:
            QMessageBox.information(self, "Output folder", "No output folder is available yet.")
            return
        folder.mkdir(parents=True, exist_ok=True)
        open_folder_in_explorer(folder)


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyleSheet(qss())
    window = VisualPromptRosbagWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
