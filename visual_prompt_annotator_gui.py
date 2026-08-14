from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCloseEvent, QImage, QImageReader, QKeyEvent, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)


APP_TITLE = "K01 YOLOE Visual Prompt Annotator"
ANNOTATION_FILENAME = "visual_prompts.json"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ("water dispenser", "elevator door")
CLASS_COLORS = {
    "water dispenser": QColor("#22d3ee"),
    "elevator door": QColor("#facc15"),
}


def app_style() -> str:
    return """
        QWidget { background: #111318; color: #e8e8ea; font-size: 13px; }
        QMainWindow { background: #0e1015; }
        QGroupBox {
            border: 1px solid #2a2f3a; border-radius: 9px; margin-top: 10px;
            padding-top: 12px; background: #151923;
        }
        QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; font-weight: 600; }
        QListWidget, QComboBox {
            background: #0f131a; border: 1px solid #2b3140; border-radius: 7px;
            padding: 7px; selection-background-color: #2f7cff;
        }
        QPushButton {
            background: #263142; border: 1px solid #3a475d; border-radius: 7px;
            padding: 8px 11px; font-weight: 600;
        }
        QPushButton:hover { background: #314158; }
        QPushButton:disabled { color: #707785; background: #1d222c; }
        QPushButton#primaryButton { background: #2f7cff; border-color: #4189ff; }
        QLabel#helpLabel { color: #aeb7c6; }
        QLabel#statusLabel { background: #0f131a; border-radius: 6px; padding: 7px; }
    """


class AnnotationCanvas(QWidget):
    box_created = Signal(object)
    selection_changed = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(640, 480)
        self.setMouseTracking(True)
        self.image = QImage()
        self.objects: list[dict[str, object]] = []
        self.selected_index = -1
        self.drag_start: QPointF | None = None
        self.drag_current: QPointF | None = None
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_image(self, image: QImage, objects: list[dict[str, object]]) -> None:
        self.image = image
        self.objects = objects
        self.selected_index = -1
        self.drag_start = None
        self.drag_current = None
        self.update()

    def set_selected_index(self, index: int) -> None:
        self.selected_index = index if 0 <= index < len(self.objects) else -1
        self.update()

    def image_rect(self) -> QRectF:
        if self.image.isNull():
            return QRectF()
        available = self.rect().adjusted(12, 12, -12, -12)
        scale = min(available.width() / self.image.width(), available.height() / self.image.height())
        width = self.image.width() * scale
        height = self.image.height() * scale
        left = available.left() + (available.width() - width) / 2
        top = available.top() + (available.height() - height) / 2
        return QRectF(left, top, width, height)

    def widget_to_image(self, point: QPointF) -> QPointF | None:
        target = self.image_rect()
        if target.isEmpty() or not target.contains(point):
            return None
        x = (point.x() - target.left()) * self.image.width() / target.width()
        y = (point.y() - target.top()) * self.image.height() / target.height()
        return QPointF(
            max(0.0, min(float(self.image.width() - 1), x)),
            max(0.0, min(float(self.image.height() - 1), y)),
        )

    def image_to_widget_rect(self, bbox: list[int]) -> QRectF:
        target = self.image_rect()
        sx = target.width() / self.image.width()
        sy = target.height() / self.image.height()
        x1, y1, x2, y2 = bbox
        return QRectF(target.left() + x1 * sx, target.top() + y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#05070a"))
        if self.image.isNull():
            painter.setPen(QColor("#9aa4b3"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open a reference photo folder")
            return

        target = self.image_rect()
        painter.drawImage(target, self.image)
        for index, obj in enumerate(self.objects):
            class_name = str(obj.get("class", "object"))
            bbox = [int(value) for value in obj.get("bbox", [])]
            if len(bbox) != 4:
                continue
            color = CLASS_COLORS.get(class_name, QColor("#ffffff"))
            pen = QPen(color, 4 if index == self.selected_index else 2)
            painter.setPen(pen)
            box_rect = self.image_to_widget_rect(bbox)
            painter.drawRect(box_rect)
            label_rect = QRectF(box_rect.left(), max(target.top(), box_rect.top() - 24), max(125, box_rect.width()), 24)
            painter.fillRect(label_rect, QColor(color.red(), color.green(), color.blue(), 205))
            painter.setPen(QColor("#05070a"))
            painter.drawText(label_rect.adjusted(5, 0, -3, 0), Qt.AlignmentFlag.AlignVCenter, class_name)

        if self.drag_start is not None and self.drag_current is not None:
            start = self.image_to_widget_point(self.drag_start)
            current = self.image_to_widget_point(self.drag_current)
            painter.setPen(QPen(QColor("#ffffff"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(QRectF(start, current).normalized())

    def image_to_widget_point(self, point: QPointF) -> QPointF:
        target = self.image_rect()
        return QPointF(
            target.left() + point.x() * target.width() / self.image.width(),
            target.top() + point.y() * target.height() / self.image.height(),
        )

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        point = self.widget_to_image(event.position())
        if point is None:
            return
        self.drag_start = point
        self.drag_current = point
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self.drag_start is None:
            return
        point = self.widget_to_image(event.position())
        if point is not None:
            self.drag_current = point
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or self.drag_start is None:
            return
        end = self.widget_to_image(event.position()) or self.drag_current
        start = self.drag_start
        self.drag_start = None
        self.drag_current = None
        if end is None:
            self.update()
            return

        x1, x2 = sorted((int(round(start.x())), int(round(end.x()))))
        y1, y2 = sorted((int(round(start.y())), int(round(end.y()))))
        if x2 - x1 >= 8 and y2 - y1 >= 8:
            self.box_created.emit([x1, y1, x2, y2])
        else:
            selected = -1
            best_area: int | None = None
            for index, obj in enumerate(self.objects):
                bbox = [int(value) for value in obj.get("bbox", [])]
                if len(bbox) != 4:
                    continue
                bx1, by1, bx2, by2 = bbox
                if bx1 <= end.x() <= bx2 and by1 <= end.y() <= by2:
                    area = (bx2 - bx1) * (by2 - by1)
                    if best_area is None or area < best_area:
                        selected, best_area = index, area
            self.selected_index = selected
            self.selection_changed.emit(selected)
        self.update()


class VisualPromptAnnotator(QMainWindow):
    def __init__(self, auto_load_default: bool = True) -> None:
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1540, 920)
        self.root_folder: Path | None = None
        self.annotation_path: Path | None = None
        self.image_paths: list[Path] = []
        self.annotations: dict[str, dict[str, object]] = {}
        self.current_key: str | None = None

        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)

        toolbar = QHBoxLayout()
        self.open_button = QPushButton("Open Reference Folder")
        self.open_button.clicked.connect(self.choose_folder)
        self.save_button = QPushButton("Save visual_prompts.json")
        self.save_button.setObjectName("primaryButton")
        self.save_button.clicked.connect(self.save_annotations)
        self.previous_button = QPushButton("Previous")
        self.previous_button.clicked.connect(self.previous_image)
        self.next_button = QPushButton("Next")
        self.next_button.clicked.connect(self.next_image)
        toolbar.addWidget(self.open_button)
        toolbar.addWidget(self.save_button)
        toolbar.addStretch(1)
        toolbar.addWidget(self.previous_button)
        toolbar.addWidget(self.next_button)
        root_layout.addLayout(toolbar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter, stretch=1)

        image_box = QGroupBox("Reference photos")
        image_layout = QVBoxLayout(image_box)
        self.image_list = QListWidget()
        self.image_list.currentRowChanged.connect(self.load_selected_image)
        image_layout.addWidget(self.image_list)
        splitter.addWidget(image_box)

        canvas_box = QGroupBox("Draw a tight box around each object")
        canvas_layout = QVBoxLayout(canvas_box)
        self.canvas = AnnotationCanvas()
        self.canvas.box_created.connect(self.add_box)
        self.canvas.selection_changed.connect(self.sync_object_selection)
        canvas_layout.addWidget(self.canvas)
        splitter.addWidget(canvas_box)

        controls_box = QGroupBox("Annotation")
        controls_layout = QVBoxLayout(controls_box)
        controls_layout.addWidget(QLabel("Class for the next box"))
        self.class_combo = QComboBox()
        self.class_combo.addItems(CLASS_NAMES)
        controls_layout.addWidget(self.class_combo)

        controls_layout.addWidget(QLabel("Objects in current photo"))
        self.object_list = QListWidget()
        self.object_list.currentRowChanged.connect(self.select_object)
        controls_layout.addWidget(self.object_list, stretch=1)

        self.delete_button = QPushButton("Delete Selected Box")
        self.delete_button.clicked.connect(self.delete_selected_box)
        self.undo_button = QPushButton("Undo Last Box")
        self.undo_button.clicked.connect(self.undo_last_box)
        self.clear_button = QPushButton("Clear Current Image")
        self.clear_button.clicked.connect(self.clear_current_image)
        controls_layout.addWidget(self.delete_button)
        controls_layout.addWidget(self.undo_button)
        controls_layout.addWidget(self.clear_button)

        help_label = QLabel(
            "操作：先選類別，再於照片上按住滑鼠左鍵拖曳。單擊既有框可選取；Delete 刪除。"
            "電梯照片若有兩個入口，請分別畫兩個框。框會存成座標，原始照片不會被修改。"
        )
        help_label.setObjectName("helpLabel")
        help_label.setWordWrap(True)
        controls_layout.addWidget(help_label)
        splitter.addWidget(controls_box)
        splitter.setSizes([280, 940, 300])

        self.status_label = QLabel("No reference folder loaded")
        self.status_label.setObjectName("statusLabel")
        root_layout.addWidget(self.status_label)

        self.update_controls()
        default_folder = Path(__file__).resolve().parent / "reference_photos"
        if auto_load_default and default_folder.is_dir():
            QTimer.singleShot(0, lambda: self.load_folder(default_folder))

    def choose_folder(self) -> None:
        initial = str(self.root_folder or Path(__file__).resolve().parent)
        selected = QFileDialog.getExistingDirectory(self, "Select reference photo folder", initial)
        if selected:
            self.load_folder(Path(selected))

    def load_folder(self, folder: Path) -> None:
        folder = folder.expanduser().resolve()
        images = sorted(
            path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not images:
            QMessageBox.information(self, "Reference photos", "No supported image files were found.")
            return

        self.root_folder = folder
        self.annotation_path = folder / ANNOTATION_FILENAME
        self.image_paths = images
        self.annotations = self.read_annotations(self.annotation_path)
        self.current_key = None
        self.image_list.clear()
        for path in images:
            self.image_list.addItem(path.relative_to(folder).as_posix())
        self.refresh_image_list_labels()
        self.image_list.setCurrentRow(0)
        self.update_controls()

    @staticmethod
    def read_annotations(path: Path) -> dict[str, dict[str, object]]:
        if not path.is_file():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            images = payload.get("images", {})
            return images if isinstance(images, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def load_selected_image(self, row: int) -> None:
        if not (0 <= row < len(self.image_paths)) or self.root_folder is None:
            self.current_key = None
            self.canvas.set_image(QImage(), [])
            self.refresh_object_list()
            self.update_controls()
            return

        path = self.image_paths[row]
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            QMessageBox.warning(self, "Image error", f"Could not read image:\n{path}")
            return

        key = path.relative_to(self.root_folder).as_posix()
        self.current_key = key
        record = self.annotations.setdefault(
            key,
            {"width": image.width(), "height": image.height(), "objects": []},
        )
        record["width"] = image.width()
        record["height"] = image.height()
        objects = record.setdefault("objects", [])
        if not isinstance(objects, list):
            objects = []
            record["objects"] = objects
        self.canvas.set_image(image, objects)
        self.refresh_object_list()
        self.update_controls()

    def current_objects(self) -> list[dict[str, object]]:
        if self.current_key is None:
            return []
        record = self.annotations.get(self.current_key, {})
        objects = record.get("objects", [])
        return objects if isinstance(objects, list) else []

    def add_box(self, bbox: object) -> None:
        if self.current_key is None or not isinstance(bbox, list):
            return
        objects = self.current_objects()
        objects.append({"class": self.class_combo.currentText(), "bbox": [int(value) for value in bbox]})
        self.canvas.set_selected_index(len(objects) - 1)
        self.refresh_object_list()
        self.object_list.setCurrentRow(len(objects) - 1)
        self.after_annotation_change()

    def select_object(self, row: int) -> None:
        self.canvas.set_selected_index(row)
        self.update_controls()

    def sync_object_selection(self, row: int) -> None:
        self.object_list.blockSignals(True)
        self.object_list.setCurrentRow(row)
        self.object_list.blockSignals(False)
        self.update_controls()

    def delete_selected_box(self) -> None:
        row = self.object_list.currentRow()
        objects = self.current_objects()
        if 0 <= row < len(objects):
            objects.pop(row)
            self.refresh_object_list()
            self.after_annotation_change()

    def undo_last_box(self) -> None:
        objects = self.current_objects()
        if objects:
            objects.pop()
            self.refresh_object_list()
            self.after_annotation_change()

    def clear_current_image(self) -> None:
        objects = self.current_objects()
        if not objects:
            return
        answer = QMessageBox.question(self, "Clear boxes", "Remove every box from the current image?")
        if answer == QMessageBox.StandardButton.Yes:
            objects.clear()
            self.refresh_object_list()
            self.after_annotation_change()

    def refresh_object_list(self) -> None:
        objects = self.current_objects()
        selected = self.canvas.selected_index
        self.object_list.blockSignals(True)
        self.object_list.clear()
        for index, obj in enumerate(objects, start=1):
            bbox = ", ".join(str(value) for value in obj.get("bbox", []))
            self.object_list.addItem(f"{index}. {obj.get('class', 'object')} [{bbox}]")
        if 0 <= selected < len(objects):
            self.object_list.setCurrentRow(selected)
        self.object_list.blockSignals(False)
        self.canvas.objects = objects
        self.canvas.set_selected_index(self.object_list.currentRow())
        self.update_controls()

    def refresh_image_list_labels(self) -> None:
        if self.root_folder is None:
            return
        current_row = self.image_list.currentRow()
        self.image_list.blockSignals(True)
        for row, path in enumerate(self.image_paths):
            key = path.relative_to(self.root_folder).as_posix()
            count = len(self.annotations.get(key, {}).get("objects", []))
            marker = f"[{count}]" if count else "[ ]"
            self.image_list.item(row).setText(f"{marker} {key}")
        self.image_list.blockSignals(False)
        if current_row >= 0:
            self.image_list.setCurrentRow(current_row)

    def after_annotation_change(self) -> None:
        self.refresh_image_list_labels()
        self.save_annotations(silent=True)
        self.update_controls()

    def save_annotations(self, silent: bool = False) -> None:
        if self.root_folder is None or self.annotation_path is None:
            if not silent:
                QMessageBox.information(self, "Save annotations", "Open a reference photo folder first.")
            return
        payload = {
            "schema_version": 1,
            "coordinate_format": "xyxy_pixels",
            "orientation": "exif_auto_transformed",
            "classes": list(CLASS_NAMES),
            "source_folder": str(self.root_folder),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "images": self.annotations,
        }
        self.annotation_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.status_label.setText(f"Saved: {self.annotation_path}")
        if not silent:
            QMessageBox.information(self, "Annotations saved", f"Saved to:\n{self.annotation_path}")

    def previous_image(self) -> None:
        row = self.image_list.currentRow()
        if row > 0:
            self.image_list.setCurrentRow(row - 1)

    def next_image(self) -> None:
        row = self.image_list.currentRow()
        if row + 1 < self.image_list.count():
            self.image_list.setCurrentRow(row + 1)

    def update_controls(self) -> None:
        has_images = bool(self.image_paths)
        row = self.image_list.currentRow()
        object_count = len(self.current_objects())
        self.previous_button.setEnabled(has_images and row > 0)
        self.next_button.setEnabled(has_images and row + 1 < len(self.image_paths))
        self.save_button.setEnabled(has_images)
        self.delete_button.setEnabled(0 <= self.object_list.currentRow() < object_count)
        self.undo_button.setEnabled(object_count > 0)
        self.clear_button.setEnabled(object_count > 0)
        if has_images and self.root_folder is not None:
            annotated = sum(bool(record.get("objects")) for record in self.annotations.values())
            self.status_label.setText(
                f"Image {row + 1}/{len(self.image_paths)} | annotated {annotated}/{len(self.image_paths)} | "
                f"current boxes {object_count} | output: {self.root_folder / ANNOTATION_FILENAME}"
            )

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.matches(QKeySequence.StandardKey.Save):
            self.save_annotations()
        elif event.key() == Qt.Key.Key_Left:
            self.previous_image()
        elif event.key() == Qt.Key.Key_Right:
            self.next_image()
        elif event.key() in {Qt.Key.Key_Delete, Qt.Key.Key_Backspace}:
            self.delete_selected_box()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self.root_folder is not None:
            self.save_annotations(silent=True)
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyleSheet(app_style())
    window = VisualPromptAnnotator()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
