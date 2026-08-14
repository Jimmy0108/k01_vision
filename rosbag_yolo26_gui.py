from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QThread, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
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
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

import process_rosbag_yolo26 as pipeline
import process_rosbag_yoloe_hybrid as hybrid_pipeline


APP_TITLE = "K01 YOLOE Zero-Shot ROS2 GUI"


def qss() -> str:
    return """
        QWidget {
            background: #111318;
            color: #e8e8ea;
            font-size: 13px;
        }
        QMainWindow {
            background: #0e1015;
        }
        QGroupBox {
            border: 1px solid #2a2f3a;
            border-radius: 10px;
            margin-top: 10px;
            padding-top: 12px;
            background: #151923;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 12px;
            padding: 0 6px;
            color: #ffffff;
            font-weight: 600;
        }
        QComboBox, QLineEdit, QPlainTextEdit, QListWidget, QSpinBox, QDoubleSpinBox {
            background: #0f131a;
            border: 1px solid #2b3140;
            border-radius: 8px;
            padding: 8px;
            selection-background-color: #2f7cff;
        }
        QPushButton {
            background: #263142;
            border: 1px solid #3a475d;
            border-radius: 8px;
            padding: 8px 12px;
            font-weight: 600;
        }
        QPushButton:hover {
            background: #314158;
        }
        QPushButton:disabled {
            background: #1f2330;
            color: #6d7380;
        }
        QPushButton#primaryButton {
            background: #2f7cff;
            border: 1px solid #4189ff;
        }
        QPushButton#primaryButton:hover {
            background: #4b8dff;
        }
        QLabel#previewLabel {
            background: #06070a;
            border: 1px solid #2a2f3a;
            border-radius: 10px;
        }
        QProgressBar {
            border: 1px solid #2b3140;
            border-radius: 8px;
            background: #0f131a;
            text-align: center;
            height: 18px;
        }
        QProgressBar::chunk {
            border-radius: 8px;
            background: #2f7cff;
        }
        QSlider::groove:horizontal {
            height: 6px;
            background: #242936;
            border-radius: 3px;
        }
        QSlider::handle:horizontal {
            width: 16px;
            margin: -6px 0;
            border-radius: 8px;
            background: #2f7cff;
        }
        QScrollArea {
            border: none;
            background: transparent;
        }
        QScrollBar:vertical {
            background: #0f131a;
            width: 12px;
            margin: 2px 0;
            border-radius: 6px;
        }
        QScrollBar::handle:vertical {
            background: #3a475d;
            min-height: 36px;
            border-radius: 6px;
        }
        QScrollBar::handle:vertical:hover {
            background: #4b8dff;
        }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
            height: 0;
        }
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
            background: transparent;
        }
    """


def open_folder_in_explorer(folder: Path) -> None:
    if os.name == "nt":
        os.startfile(str(folder))  # noqa: S606 - local GUI utility
    else:
        import subprocess

        subprocess.Popen(["xdg-open", str(folder)])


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
    finished_with_output = Signal(object)
    failed = Signal(str)

    def __init__(self, args: object) -> None:
        super().__init__()
        self.args = args

    def run(self) -> None:
        emitter = LogEmitter()
        emitter.message.connect(self.log.emit)
        handler = QtLogHandler(emitter.message)
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))

        active_pipeline = (
            hybrid_pipeline if getattr(self.args, "mode", "text") in {"hybrid", "hybrid_floor"} else pipeline
        )
        logger = active_pipeline.LOGGER
        old_handlers = list(logger.handlers)
        old_level = logger.level
        logger.handlers = [handler]
        logger.setLevel(logging.INFO)

        try:
            result = active_pipeline.process_bags(self.args)
            if not result.output_dirs:
                failure_text = "; ".join(f"{bag}: {message}" for bag, message in result.failures)
                raise RuntimeError(f"No rosbag job completed successfully. {failure_text}")
            self.finished_with_output.emit(
                {
                    "output_dirs": [str(path) for path in result.output_dirs],
                    "failures": [(str(path), message) for path, message in result.failures],
                }
            )
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
        finally:
            logger.handlers = old_handlers
            logger.setLevel(old_level)


class VideoPreviewWidget(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.capture: cv2.VideoCapture | None = None
        self.video_path: Path | None = None
        self.frame_count = 0
        self.fps = 0.0
        self.current_frame_index = 0

        self.preview_label = QLabel("Select an output video to preview")
        self.preview_label.setObjectName("previewLabel")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(640, 360)
        self.preview_label.setScaledContents(False)

        self.status_label = QLabel("No video loaded")
        self.play_button = QPushButton("Play")
        self.stop_button = QPushButton("Stop")
        self.position_slider = QSlider(Qt.Orientation.Horizontal)
        self.position_slider.setEnabled(False)
        self.position_slider.sliderPressed.connect(self._on_slider_pressed)
        self.position_slider.sliderReleased.connect(self._on_slider_released)
        self.position_slider.sliderMoved.connect(self._on_slider_moved)

        controls = QHBoxLayout()
        controls.addWidget(self.play_button)
        controls.addWidget(self.stop_button)

        layout = QVBoxLayout(self)
        layout.addWidget(self.preview_label, stretch=1)
        layout.addWidget(self.position_slider)
        layout.addLayout(controls)
        layout.addWidget(self.status_label)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._next_frame)
        self.play_button.clicked.connect(self.toggle_play)
        self.stop_button.clicked.connect(self.stop)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.release_capture()
        super().closeEvent(event)

    def release_capture(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def _set_placeholder(self, text: str) -> None:
        self.preview_label.setPixmap(QPixmap())
        self.preview_label.setText(text)

    def _frame_to_pixmap(self, frame: np.ndarray) -> QPixmap:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(rgb.data, width, height, channels * width, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(image.copy())
        return pixmap

    def _render_current_frame(self) -> None:
        if self.capture is None:
            return
        ok, frame = self.capture.read()
        if not ok:
            self.stop()
            return
        self.current_frame_index = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES))
        self._update_preview(frame)
        self._sync_slider()

    def _update_preview(self, frame: np.ndarray) -> None:
        pixmap = self._frame_to_pixmap(frame)
        scaled = pixmap.scaled(self.preview_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.preview_label.setPixmap(scaled)
        self.preview_label.setText("")

    def _sync_slider(self) -> None:
        if self.frame_count > 0:
            self.position_slider.blockSignals(True)
            self.position_slider.setValue(self.current_frame_index)
            self.position_slider.blockSignals(False)

    def _on_slider_pressed(self) -> None:
        self.timer.stop()

    def _on_slider_moved(self, value: int) -> None:
        if self.capture is None:
            return
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, value)
        ok, frame = self.capture.read()
        if ok:
            self.current_frame_index = value
            self._update_preview(frame)
            self.status_label.setText(f"Frame {value + 1}/{self.frame_count}")

    def _on_slider_released(self) -> None:
        if self.capture is not None and self.play_button.text() == "Pause":
            self.timer.start(max(1, int(1000 / max(self.fps, 1.0))))

    def load_video(self, video_path: Path) -> None:
        self.stop()
        self.release_capture()
        self.video_path = video_path
        self.capture = cv2.VideoCapture(str(video_path))
        if not self.capture.isOpened():
            self._set_placeholder(f"Unable to open video\n{video_path}")
            self.status_label.setText("Failed to open video")
            return

        self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS)) or 30.0
        self.position_slider.setEnabled(True)
        self.position_slider.setMinimum(0)
        self.position_slider.setMaximum(max(0, self.frame_count - 1))
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = self.capture.read()
        if ok:
            self.current_frame_index = 0
            self._update_preview(frame)
            self.status_label.setText(f"{video_path.name} | 1/{self.frame_count} frames")
        else:
            self._set_placeholder(f"No frames in\n{video_path.name}")
            self.status_label.setText("Empty video")

    def toggle_play(self) -> None:
        if self.capture is None:
            return
        if self.timer.isActive():
            self.timer.stop()
            self.play_button.setText("Play")
        else:
            interval_ms = max(1, int(1000 / max(self.fps, 1.0)))
            self.timer.start(interval_ms)
            self.play_button.setText("Pause")

    def stop(self) -> None:
        self.timer.stop()
        self.play_button.setText("Play")
        if self.capture is not None:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
            if ok:
                self.current_frame_index = 0
                self._update_preview(frame)
                self._sync_slider()

    def _next_frame(self) -> None:
        if self.capture is None:
            self.timer.stop()
            return
        ok, frame = self.capture.read()
        if not ok:
            self.timer.stop()
            self.play_button.setText("Play")
            return
        self.current_frame_index = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        self._update_preview(frame)
        self.status_label.setText(f"Frame {self.current_frame_index + 1}/{self.frame_count}")
        self._sync_slider()


@dataclass
class RunConfig:
    mode: str
    bag_dirs: list[Path]
    output_dir: Path | None
    topic: str
    weights: str
    device: str | None
    imgsz: int
    conf: float
    fps: float
    max_frames: int
    prompt_profile: str | None
    prompts: list[str]
    annotations: Path
    reference_selection: Path
    visual_conf: float | None
    elevator_text_conf: float
    visual_interval: int
    min_box_area_pct: float
    same_class_iou: float
    cross_class_iou: float
    half: bool
    verbose: bool


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1560, 920)
        self.worker: ProcessingWorker | None = None
        self.completed_output_dirs: list[Path] = []

        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter)

        left_panel = self._build_left_panel()
        right_panel = self._build_right_panel()
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([560, 1000])

        self._load_defaults()
        self.device_edit.textChanged.connect(self.sync_precision_controls)

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        input_box = QGroupBox("Input and Run")
        form = QFormLayout(input_box)

        self.bag_list = QListWidget()
        self.bag_list.setMinimumHeight(105)
        self.bag_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.add_bag_button = QPushButton("Add Bag")
        self.add_bag_button.clicked.connect(self.add_bag_dir)
        self.add_parent_button = QPushButton("Add Parent")
        self.add_parent_button.clicked.connect(self.add_bags_from_parent)
        self.remove_bag_button = QPushButton("Remove Selected")
        self.remove_bag_button.clicked.connect(self.remove_selected_bags)
        self.clear_bags_button = QPushButton("Clear")
        self.clear_bags_button.clicked.connect(self.clear_bags)
        bag_picker = QWidget()
        bag_picker_layout = QVBoxLayout(bag_picker)
        bag_picker_layout.setContentsMargins(0, 0, 0, 0)
        bag_picker_layout.addWidget(self.bag_list)
        bag_buttons = QHBoxLayout()
        bag_buttons.addWidget(self.add_bag_button)
        bag_buttons.addWidget(self.add_parent_button)
        bag_buttons.addWidget(self.remove_bag_button)
        bag_buttons.addWidget(self.clear_bags_button)
        bag_picker_layout.addLayout(bag_buttons)

        self.output_dir_edit = QLineEdit()
        self.output_dir_button = QPushButton("Browse")
        self.output_dir_button.clicked.connect(self.browse_output_dir)
        output_row = QWidget()
        output_row_layout = QHBoxLayout(output_row)
        output_row_layout.setContentsMargins(0, 0, 0, 0)
        output_row_layout.addWidget(self.output_dir_edit)
        output_row_layout.addWidget(self.output_dir_button)

        self.topic_edit = QLineEdit()
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Text Prompt — 5/6 classes", "text")
        self.mode_combo.addItem("Hybrid — Text + Elevator Assist + Visual", "hybrid")
        self.mode_combo.addItem("Hybrid 6 classes + Floor", "hybrid_floor")
        self.mode_combo.addItem("Floor — Text Prompt segmentation", "floor")
        self.mode_combo.currentIndexChanged.connect(self.sync_mode)
        self.model_combo = QComboBox()
        for label, weights in pipeline.YOLOE_MODEL_PRESETS.items():
            self.model_combo.addItem(label, weights)
        self.model_combo.addItem("Custom weights...", None)
        self.model_combo.currentIndexChanged.connect(self.sync_model_selection)
        self.weights_edit = QLineEdit()
        self.weights_button = QPushButton("Browse")
        self.weights_button.clicked.connect(self.browse_weights)
        weights_row = QWidget()
        weights_row_layout = QHBoxLayout(weights_row)
        weights_row_layout.setContentsMargins(0, 0, 0, 0)
        weights_row_layout.addWidget(self.weights_edit)
        weights_row_layout.addWidget(self.weights_button)
        self.device_edit = QLineEdit()
        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(64, 4096)
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.0, 1.0)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setDecimals(2)
        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(1.0, 240.0)
        self.fps_spin.setSingleStep(1.0)
        self.max_frames_spin = QSpinBox()
        self.max_frames_spin.setRange(0, 1_000_000)
        self.prompt_profile_combo = QComboBox()
        for profile_key, profile in pipeline.PROMPT_PROFILE_PRESETS.items():
            if profile.get("show_in_text_gui", True) is False:
                continue
            self.prompt_profile_combo.addItem(str(profile["label"]), profile_key)
        self.prompt_profile_combo.addItem("Custom — Edit prompts manually", None)
        self.prompt_profile_combo.currentIndexChanged.connect(self.sync_prompt_profile)
        self.prompts_edit = QLineEdit()
        self.annotations_edit = QLineEdit()
        self.annotations_button = QPushButton("Browse")
        self.annotations_button.clicked.connect(self.browse_annotations)
        annotations_row = QWidget()
        annotations_row_layout = QHBoxLayout(annotations_row)
        annotations_row_layout.setContentsMargins(0, 0, 0, 0)
        annotations_row_layout.addWidget(self.annotations_edit)
        annotations_row_layout.addWidget(self.annotations_button)
        self.reference_selection_edit = QLineEdit()
        self.reference_selection_button = QPushButton("Browse")
        self.reference_selection_button.clicked.connect(self.browse_reference_selection)
        reference_selection_row = QWidget()
        reference_selection_layout = QHBoxLayout(reference_selection_row)
        reference_selection_layout.setContentsMargins(0, 0, 0, 0)
        reference_selection_layout.addWidget(self.reference_selection_edit)
        reference_selection_layout.addWidget(self.reference_selection_button)
        self.visual_conf_spin = QDoubleSpinBox()
        self.visual_conf_spin.setRange(0.0, 1.0)
        self.visual_conf_spin.setSingleStep(0.05)
        self.visual_conf_spin.setDecimals(2)
        self.visual_conf_spin.setSpecialValueText("Profile thresholds")
        self.visual_conf_spin.setToolTip(
            "0 uses each Visual class threshold from the reference profile; a non-zero value overrides both classes."
        )
        self.visual_interval_spin = QSpinBox()
        self.visual_interval_spin.setRange(1, 120)
        self.visual_interval_spin.setToolTip("Run both Visual Prompt passes every N frames; intermediate frames reuse the latest result.")
        self.min_box_area_spin = QDoubleSpinBox()
        self.min_box_area_spin.setRange(0.0, 100.0)
        self.min_box_area_spin.setSingleStep(0.05)
        self.min_box_area_spin.setDecimals(2)
        self.min_box_area_spin.setSuffix(" %")
        self.min_box_area_spin.setToolTip("Remove boxes smaller than this percentage of the full image. 0 disables filtering.")
        self.half_check = QCheckBox("Use half precision on CUDA")
        self.verbose_check = QCheckBox("Verbose logs")

        form.addRow("Rosbag queue", bag_picker)
        form.addRow("Output folder/root", output_row)
        form.addRow("Topic", self.topic_edit)
        form.addRow("Detection mode", self.mode_combo)
        form.addRow("Model preset", self.model_combo)
        form.addRow("Weights", weights_row)
        form.addRow("Device", self.device_edit)
        form.addRow("Image size", self.imgsz_spin)
        form.addRow("Confidence", self.conf_spin)
        form.addRow("FPS", self.fps_spin)
        form.addRow("Max frames", self.max_frames_spin)
        form.addRow("Prompt profile", self.prompt_profile_combo)
        form.addRow("Text prompts", self.prompts_edit)
        form.addRow("Visual annotations", annotations_row)
        form.addRow("Reference evaluation", reference_selection_row)
        form.addRow("Visual confidence", self.visual_conf_spin)
        form.addRow("Visual interval", self.visual_interval_spin)
        form.addRow("Min box area", self.min_box_area_spin)
        form.addRow("Precision", self.half_check)
        form.addRow("", self.verbose_check)

        self.run_button = QPushButton("Run Processing")
        self.run_button.setObjectName("primaryButton")
        self.run_button.clicked.connect(self.start_processing)
        self.open_output_button = QPushButton("Open Output Folder")
        self.open_output_button.clicked.connect(self.open_output_folder)

        buttons = QHBoxLayout()
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.open_output_button)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)

        input_box.setMinimumHeight(input_box.sizeHint().height())
        self.input_scroll_area = QScrollArea()
        self.input_scroll_area.setObjectName("inputScrollArea")
        self.input_scroll_area.setWidgetResizable(True)
        self.input_scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.input_scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.input_scroll_area.setMinimumHeight(420)
        self.input_scroll_area.setWidget(input_box)

        layout.addWidget(self.input_scroll_area, stretch=3)
        layout.addLayout(buttons)
        layout.addWidget(self.progress_bar)

        log_box = QGroupBox("Run Log")
        log_layout = QVBoxLayout(log_box)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        log_layout.addWidget(self.log_view)
        layout.addWidget(log_box, stretch=1)

        return panel

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        output_box = QGroupBox("Generated Videos")
        output_layout = QVBoxLayout(output_box)
        self.output_list = QListWidget()
        self.output_list.itemSelectionChanged.connect(self.on_output_selection_changed)
        output_layout.addWidget(self.output_list)

        preview_box = QGroupBox("Preview")
        preview_layout = QVBoxLayout(preview_box)
        self.preview_widget = VideoPreviewWidget()
        preview_layout.addWidget(self.preview_widget)

        layout.addWidget(output_box, stretch=1)
        layout.addWidget(preview_box, stretch=2)
        return panel

    def _load_defaults(self) -> None:
        root = Path(__file__).resolve().parent
        self.topic_edit.setText(pipeline.DEFAULT_TOPIC)
        self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData("text")))
        default_index = self.model_combo.findData(pipeline.DEFAULT_YOLOE_WEIGHTS)
        self.model_combo.setCurrentIndex(max(0, default_index))
        self.sync_model_selection()
        self.device_edit.setText("cuda:0")
        self.device_edit.setPlaceholderText("Use cpu, cuda:0, gpu, or auto")
        self.imgsz_spin.setValue(640)
        self.conf_spin.setValue(0.25)
        self.fps_spin.setValue(30.0)
        self.max_frames_spin.setValue(0)
        self.annotations_edit.setText(str(root / "reference_photos" / "visual_prompts.json"))
        self.reference_selection_edit.setText(str(root / "visual_prompt_profiles" / "reference_evaluation.json"))
        self.visual_conf_spin.setValue(0.0)
        self.visual_interval_spin.setValue(5)
        self.min_box_area_spin.setValue(0.20)
        baseline_index = self.prompt_profile_combo.findData("baseline")
        self.prompt_profile_combo.setCurrentIndex(max(0, baseline_index))
        self.sync_prompt_profile()
        self.output_dir_edit.setPlaceholderText("Optional: batch output root; blank writes inside each bag")
        self.sync_mode()
        self.sync_precision_controls()

    def sync_precision_controls(self) -> None:
        normalized = pipeline.normalize_device_text(self.device_edit.text())
        cuda_selected = bool(normalized and normalized.startswith("cuda"))
        hybrid_selected = self.mode_combo.currentData() in {"hybrid", "hybrid_floor"}
        self.half_check.setEnabled(cuda_selected and not hybrid_selected)
        if not cuda_selected or hybrid_selected:
            self.half_check.setChecked(False)

    def sync_mode(self) -> None:
        selected_mode = self.mode_combo.currentData()
        hybrid_selected = selected_mode in {"hybrid", "hybrid_floor"}
        floor_selected = selected_mode == "floor"
        self.annotations_edit.setEnabled(hybrid_selected)
        self.annotations_button.setEnabled(hybrid_selected)
        self.reference_selection_edit.setEnabled(hybrid_selected)
        self.reference_selection_button.setEnabled(hybrid_selected)
        self.visual_conf_spin.setEnabled(hybrid_selected)
        self.visual_interval_spin.setEnabled(hybrid_selected)
        self.min_box_area_spin.setEnabled(True)
        self.prompt_profile_combo.setEnabled(selected_mode == "text")
        if hybrid_selected:
            text_classes = (
                hybrid_pipeline.HYBRID_FLOOR_TEXT_CLASSES
                if selected_mode == "hybrid_floor"
                else hybrid_pipeline.TEXT_CLASSES
            )
            self.prompts_edit.setReadOnly(True)
            self.prompts_edit.setText(", ".join(text_classes))
            self.prompts_edit.setToolTip(
                "Hybrid mode hides elevator context prompts and uses them only to confirm Visual entrance candidates."
            )
            if self.model_combo.currentData() == "yoloe-26n-seg.pt":
                balanced_index = self.model_combo.findData("yoloe-26s-seg.pt")
                if balanced_index >= 0:
                    self.model_combo.setCurrentIndex(balanced_index)
        elif floor_selected:
            self.prompts_edit.setReadOnly(True)
            self.prompts_edit.setText(", ".join(pipeline.FLOOR_PROMPTS))
            self.prompts_edit.setToolTip(
                "Floor mode fixes three Text Prompts and merges their output labels into one floor class."
            )
            if self.model_combo.currentData() == "yoloe-26n-seg.pt":
                balanced_index = self.model_combo.findData("yoloe-26s-seg.pt")
                if balanced_index >= 0:
                    self.model_combo.setCurrentIndex(balanced_index)
        else:
            self.sync_prompt_profile()
        self.sync_precision_controls()

    def sync_model_selection(self) -> None:
        preset_weights = self.model_combo.currentData()
        custom_selected = preset_weights is None
        self.weights_edit.setReadOnly(not custom_selected)
        self.weights_button.setEnabled(custom_selected)
        if preset_weights is not None:
            self.weights_edit.setText(str(preset_weights))
        elif self.weights_edit.text() in pipeline.YOLOE_MODEL_PRESETS.values():
            self.weights_edit.clear()
        self.weights_edit.setPlaceholderText("Select a custom .pt weight file")

    def sync_prompt_profile(self) -> None:
        selected_mode = self.mode_combo.currentData()
        if selected_mode in {"hybrid", "hybrid_floor"}:
            text_classes = (
                hybrid_pipeline.HYBRID_FLOOR_TEXT_CLASSES
                if selected_mode == "hybrid_floor"
                else hybrid_pipeline.TEXT_CLASSES
            )
            self.prompts_edit.setReadOnly(True)
            self.prompts_edit.setText(", ".join(text_classes))
            return
        if selected_mode == "floor":
            self.prompts_edit.setReadOnly(True)
            self.prompts_edit.setText(", ".join(pipeline.FLOOR_PROMPTS))
            return
        profile_key = self.prompt_profile_combo.currentData()
        custom_selected = profile_key is None
        self.prompts_edit.setReadOnly(not custom_selected)
        if custom_selected:
            self.prompts_edit.setToolTip("Custom prompts are shown directly and are not alias-merged or hidden.")
            return

        profile = pipeline.PROMPT_PROFILE_PRESETS[str(profile_key)]
        prompts = [str(prompt) for prompt, _ in profile["prompt_map"]]
        self.prompts_edit.setText(", ".join(prompts))
        self.prompts_edit.setToolTip(str(profile["description"]))
        recommended_conf = profile.get("recommended_conf")
        if recommended_conf is not None:
            self.conf_spin.setValue(float(recommended_conf))

    def browse_weights(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Select YOLOE weights", "", "PyTorch weights (*.pt);;All files (*)")
        if filename:
            self.weights_edit.setText(filename)

    def browse_annotations(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Select visual_prompts.json", "", "JSON (*.json)")
        if filename:
            self.annotations_edit.setText(filename)

    def browse_reference_selection(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select reference_evaluation.json",
            "",
            "JSON (*.json)",
        )
        if filename:
            self.reference_selection_edit.setText(filename)

    def append_log(self, message: str) -> None:
        self.log_view.appendPlainText(message)
        cursor = self.log_view.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.log_view.setTextCursor(cursor)

    def add_bag_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select rosbag2 folder or a parent folder")
        if not folder:
            return
        added = self.add_bag_paths([Path(folder)])
        if added:
            self.append_log(f"Added {added} rosbag folder(s).")

    def add_bags_from_parent(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select parent folder containing rosbag2 folders")
        if not folder:
            return
        bag_dirs = sorted(metadata.parent for metadata in Path(folder).expanduser().resolve().rglob("metadata.yaml"))
        if not bag_dirs:
            QMessageBox.information(self, "Rosbag queue", "No metadata.yaml files were found under this folder.")
            return
        added = self.add_bag_paths(bag_dirs)
        self.append_log(f"Added {added} rosbag folder(s) from parent; {len(bag_dirs) - added} duplicate(s) skipped.")

    def add_bag_paths(self, paths: list[Path]) -> int:
        existing = {self.bag_list.item(i).text() for i in range(self.bag_list.count())}
        added = 0
        invalid_paths: list[Path] = []
        for path in paths:
            resolved_path = path.expanduser().resolve()
            bag_dirs = self.discover_bag_dirs(resolved_path)
            if not bag_dirs:
                invalid_paths.append(resolved_path)
                continue
            for bag_dir in bag_dirs:
                resolved = str(bag_dir)
                if resolved in existing:
                    continue
                self.bag_list.addItem(resolved)
                existing.add(resolved)
                added += 1
        for invalid_path in invalid_paths:
            self.append_log(f"Skipped folder with no metadata.yaml: {invalid_path}")
        return added

    @staticmethod
    def discover_bag_dirs(path: Path) -> list[Path]:
        """Return a bag itself, or all bags recursively contained by a parent folder."""
        if not path.is_dir():
            return []
        if (path / "metadata.yaml").is_file():
            return [path]
        return sorted({metadata.parent.resolve() for metadata in path.rglob("metadata.yaml")})

    def normalize_bag_queue(self) -> tuple[int, int]:
        """Expand parent folders already present in the queue before processing."""
        queued_paths = [Path(self.bag_list.item(i).text()).expanduser().resolve() for i in range(self.bag_list.count())]
        normalized: list[Path] = []
        invalid_count = 0
        for path in queued_paths:
            discovered = self.discover_bag_dirs(path)
            if discovered:
                normalized.extend(discovered)
            else:
                invalid_count += 1

        unique_paths = list(dict.fromkeys(normalized))
        if unique_paths != queued_paths:
            self.bag_list.clear()
            for path in unique_paths:
                self.bag_list.addItem(str(path))
        return len(unique_paths), invalid_count

    def remove_selected_bags(self) -> None:
        for item in self.bag_list.selectedItems():
            self.bag_list.takeItem(self.bag_list.row(item))

    def clear_bags(self) -> None:
        self.bag_list.clear()
        self.completed_output_dirs.clear()
        self.output_list.clear()

    def selected_bag_dirs(self) -> list[Path]:
        return [Path(self.bag_list.item(i).text()).expanduser().resolve() for i in range(self.bag_list.count())]

    def browse_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select output folder")
        if not folder:
            return
        self.output_dir_edit.setText(folder)
        self.refresh_output_list()

    def open_output_folder(self) -> None:
        output_dir = self.current_output_dir()
        if output_dir is None:
            QMessageBox.information(self, "Output folder", "No output folder is set yet.")
            return
        output_dir.mkdir(parents=True, exist_ok=True)
        open_folder_in_explorer(output_dir)

    def current_output_dir(self) -> Path | None:
        text = self.output_dir_edit.text().strip()
        if text:
            return Path(text).expanduser().resolve()
        if self.completed_output_dirs:
            return self.completed_output_dirs[0]
        bag_dirs = self.selected_bag_dirs()
        if bag_dirs:
            return bag_dirs[0] / self.selected_output_name()
        return None

    def selected_output_name(self) -> str:
        weights = self.weights_edit.text().strip()
        selected_mode = self.mode_combo.currentData()
        if selected_mode in {"hybrid", "hybrid_floor"}:
            return hybrid_pipeline.hybrid_output_name(weights, selected_mode == "hybrid_floor")
        if selected_mode == "floor":
            return pipeline.model_output_dir_name(weights, pipeline.FLOOR_PROMPT_PROFILE)
        return pipeline.model_output_dir_name(weights, self.prompt_profile_combo.currentData())

    def refresh_output_list(self, output_dirs: list[Path] | None = None) -> None:
        self.output_list.clear()
        candidates = output_dirs if output_dirs is not None else self.completed_output_dirs
        if not candidates:
            output_name = self.selected_output_name()
            candidates = [bag_dir / output_name for bag_dir in self.selected_bag_dirs()]
        for output_dir in candidates:
            if not output_dir.exists():
                continue
            for name in ["detection.mp4", "segmentation.mp4"]:
                video_path = output_dir / name
                if video_path.exists():
                    item = QListWidgetItem(f"{output_dir.name} / {name}")
                    item.setData(Qt.ItemDataRole.UserRole, str(video_path))
                    self.output_list.addItem(item)
        if self.output_list.count():
            self.output_list.setCurrentRow(0)

    def parse_prompts(self) -> list[str]:
        raw = self.prompts_edit.text().strip()
        if not raw:
            return list(pipeline.DEFAULT_PROMPTS)
        parts = [part.strip() for part in raw.replace(";", ",").split(",")]
        return [part for part in parts if part]

    def build_run_config(self) -> RunConfig:
        output_dir_text = self.output_dir_edit.text().strip()
        output_dir = Path(output_dir_text).expanduser().resolve() if output_dir_text else None
        device_text = pipeline.normalize_device_text(self.device_edit.text())
        selected_mode = str(self.mode_combo.currentData())
        if selected_mode == "text":
            prompt_profile = self.prompt_profile_combo.currentData()
        elif selected_mode == "floor":
            prompt_profile = pipeline.FLOOR_PROMPT_PROFILE
        else:
            prompt_profile = None
        return RunConfig(
            mode=selected_mode,
            bag_dirs=self.selected_bag_dirs(),
            output_dir=output_dir,
            topic=self.topic_edit.text().strip(),
            weights=self.weights_edit.text().strip(),
            device=device_text or None,
            imgsz=self.imgsz_spin.value(),
            conf=self.conf_spin.value(),
            fps=self.fps_spin.value(),
            max_frames=self.max_frames_spin.value(),
            prompt_profile=prompt_profile,
            prompts=self.parse_prompts(),
            annotations=Path(self.annotations_edit.text().strip()).expanduser().resolve(),
            reference_selection=Path(self.reference_selection_edit.text().strip()).expanduser().resolve(),
            visual_conf=self.visual_conf_spin.value() or None,
            elevator_text_conf=0.15,
            visual_interval=self.visual_interval_spin.value(),
            min_box_area_pct=self.min_box_area_spin.value(),
            same_class_iou=0.70,
            cross_class_iou=0.90,
            half=self.half_check.isChecked(),
            verbose=self.verbose_check.isChecked(),
        )

    def validate_config(self, config: RunConfig) -> None:
        if not config.bag_dirs:
            raise ValueError("Add at least one rosbag folder to the queue.")
        if not config.weights:
            raise ValueError("Select a model preset or a custom weights file.")
        if config.mode in {"hybrid", "hybrid_floor"}:
            if not config.annotations.is_file():
                raise FileNotFoundError(f"Visual annotations not found: {config.annotations}")
            if not config.reference_selection.is_file():
                raise FileNotFoundError(f"Reference evaluation not found: {config.reference_selection}")

    def start_processing(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "Processing", "A job is already running.")
            return

        try:
            normalized_count, invalid_count = self.normalize_bag_queue()
            if invalid_count:
                self.append_log(f"Skipped {invalid_count} queued folder(s) with no metadata.yaml.")
            if normalized_count:
                self.append_log(f"Validated rosbag queue: {normalized_count} bag(s) ready.")
            config = self.build_run_config()
            self.validate_config(config)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Invalid input", str(exc))
            return

        if config.device != self.device_edit.text().strip():
            self.device_edit.setText(config.device or "auto")

        namespace = type("Args", (), {})()
        for key, value in config.__dict__.items():
            setattr(namespace, key, value)

        self.progress_bar.setRange(0, 0)
        self.run_button.setEnabled(False)
        self.append_log(f"Starting batch processing: {len(config.bag_dirs)} rosbag folder(s)...")
        self.append_log(f"Detection mode: {config.mode}")
        if config.mode == "text":
            self.append_log(f"Prompt profile: {config.prompt_profile or 'custom'}")
            self.append_log(f"Minimum box area: {config.min_box_area_pct:.2f}%")
        elif config.mode == "floor":
            self.append_log("Floor prompts: floor, walkable ground, corridor floor")
            self.append_log("Visible output class: floor")
            self.append_log(f"Minimum box area: {config.min_box_area_pct:.2f}%")
        else:
            floor_text = ", floor, walkable ground, corridor floor" if config.mode == "hybrid_floor" else ""
            self.append_log(
                f"Hybrid classes: Text [person, car, traffic cone{floor_text}] + hidden elevator context + "
                "Visual [water dispenser, elevator entrance region]"
            )
            self.append_log(
                "Elevator context: number display (hidden, confidence 0.15)"
            )
            self.append_log("Elevator gate: Visual entrance requires same-frame hidden context confirmation")
            self.append_log(
                f"Visual interval: every {config.visual_interval} frame(s); "
                f"minimum box area: {config.min_box_area_pct:.2f}%"
            )
        self.completed_output_dirs.clear()
        self.output_list.clear()
        self.worker = ProcessingWorker(namespace)
        self.worker.log.connect(self.append_log)
        self.worker.failed.connect(self.on_processing_failed)
        self.worker.finished_with_output.connect(self.on_processing_finished)
        self.worker.start()

    @Slot(str)
    def on_processing_failed(self, message: str) -> None:
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.run_button.setEnabled(True)
        QMessageBox.critical(self, "Processing failed", message)
        self.append_log(f"ERROR {message}")

    @Slot(object)
    def on_processing_finished(self, payload: object) -> None:
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(1)
        self.run_button.setEnabled(True)
        result = dict(payload)
        self.completed_output_dirs = [Path(path) for path in result.get("output_dirs", [])]
        failures = result.get("failures", [])
        self.append_log(
            f"Batch finished: {len(self.completed_output_dirs)} succeeded, {len(failures)} failed."
        )
        for failed_path, message in failures:
            self.append_log(f"ERROR Failed bag: {failed_path} | {message}")
        self.refresh_output_list(self.completed_output_dirs)
        if self.output_list.count():
            self.output_list.setCurrentRow(0)

    def on_output_selection_changed(self) -> None:
        items = self.output_list.selectedItems()
        if not items:
            return
        path_text = items[0].data(Qt.ItemDataRole.UserRole)
        if path_text:
            self.preview_widget.load_video(Path(path_text))


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyleSheet(qss())
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
