from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


DEFAULT_VISUAL_CLASSES = ("water dispenser", "elevator door")


@dataclass(frozen=True)
class VisualPromptProfile:
    image: np.ndarray
    bboxes: list[list[int]]
    class_ids: list[int]
    class_names: list[str]
    selected_examples: list[dict[str, object]]


def load_annotation_payload(annotation_path: Path) -> dict[str, object]:
    payload = json.loads(annotation_path.expanduser().resolve().read_text(encoding="utf-8"))
    if payload.get("coordinate_format") != "xyxy_pixels":
        raise ValueError("Visual prompt annotations must use xyxy_pixels coordinates.")
    images = payload.get("images")
    if not isinstance(images, dict) or not images:
        raise ValueError("No annotated images were found.")
    return payload


def validate_annotations(annotation_path: Path) -> dict[str, object]:
    annotation_path = annotation_path.expanduser().resolve()
    payload = load_annotation_payload(annotation_path)
    source_folder = Path(str(payload.get("source_folder") or annotation_path.parent)).expanduser().resolve()
    classes = [str(name) for name in payload.get("classes", DEFAULT_VISUAL_CLASSES)]
    counts = {name: 0 for name in classes}
    annotated_images = 0
    errors: list[str] = []

    for relative_name, raw_record in payload["images"].items():
        if not isinstance(raw_record, dict):
            errors.append(f"{relative_name}: invalid image record")
            continue
        width = int(raw_record.get("width", 0))
        height = int(raw_record.get("height", 0))
        image_path = source_folder / str(relative_name)
        if not image_path.is_file():
            errors.append(f"{relative_name}: image file not found")
        objects = raw_record.get("objects", [])
        if objects:
            annotated_images += 1
        for index, obj in enumerate(objects):
            class_name = str(obj.get("class", ""))
            bbox = obj.get("bbox", [])
            if class_name not in classes:
                errors.append(f"{relative_name} object {index + 1}: unknown class {class_name!r}")
                continue
            if not isinstance(bbox, list) or len(bbox) != 4:
                errors.append(f"{relative_name} object {index + 1}: invalid bbox")
                continue
            x1, y1, x2, y2 = (int(value) for value in bbox)
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                errors.append(f"{relative_name} object {index + 1}: bbox outside {width}x{height}")
                continue
            counts[class_name] += 1

    return {
        "annotation_path": str(annotation_path),
        "source_folder": str(source_folder),
        "image_records": len(payload["images"]),
        "annotated_images": annotated_images,
        "counts": counts,
        "errors": errors,
    }


def _collect_candidates(
    payload: dict[str, object],
    annotation_path: Path,
    class_names: list[str],
) -> dict[str, list[dict[str, object]]]:
    source_folder = Path(str(payload.get("source_folder") or annotation_path.parent)).expanduser().resolve()
    candidates: dict[str, list[dict[str, object]]] = {name: [] for name in class_names}
    for relative_name, record in payload["images"].items():
        width = int(record.get("width", 0))
        height = int(record.get("height", 0))
        image_area = max(1, width * height)
        for object_index, obj in enumerate(record.get("objects", [])):
            class_name = str(obj.get("class", ""))
            if class_name not in candidates:
                continue
            bbox = [int(value) for value in obj.get("bbox", [])]
            if len(bbox) != 4:
                continue
            x1, y1, x2, y2 = bbox
            box_width, box_height = x2 - x1, y2 - y1
            if box_width < 16 or box_height < 16:
                continue
            candidates[class_name].append(
                {
                    "image": str(relative_name),
                    "image_path": str(source_folder / str(relative_name)),
                    "object_index": object_index,
                    "bbox": bbox,
                    "relative_area": box_width * box_height / image_area,
                }
            )
    for values in candidates.values():
        values.sort(key=lambda item: float(item["relative_area"]), reverse=True)
    return candidates


def _select_examples(candidates: list[dict[str, object]], maximum: int) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    used_images: set[str] = set()
    for candidate in candidates:
        image_name = str(candidate["image"])
        if image_name in used_images:
            continue
        selected.append(candidate)
        used_images.add(image_name)
        if len(selected) >= maximum:
            break
    return selected


def _place_example(
    board: np.ndarray,
    candidate: dict[str, object],
    tile_left: int,
    tile_top: int,
    tile_size: int,
    padding_ratio: float,
) -> list[int]:
    image = cv2.imread(str(candidate["image_path"]), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read reference image: {candidate['image_path']}")
    height, width = image.shape[:2]
    x1, y1, x2, y2 = [int(value) for value in candidate["bbox"]]
    pad_x = max(8, int((x2 - x1) * padding_ratio))
    pad_y = max(8, int((y2 - y1) * padding_ratio))
    crop_x1, crop_y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    crop_x2, crop_y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
    crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
    if crop.size == 0:
        raise ValueError(f"Empty reference crop for {candidate['image']}")

    margin = 8
    available = tile_size - margin * 2
    scale = min(available / crop.shape[1], available / crop.shape[0])
    resized_width = max(1, int(round(crop.shape[1] * scale)))
    resized_height = max(1, int(round(crop.shape[0] * scale)))
    resized = cv2.resize(crop, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    offset_x = tile_left + (tile_size - resized_width) // 2
    offset_y = tile_top + (tile_size - resized_height) // 2
    board[offset_y : offset_y + resized_height, offset_x : offset_x + resized_width] = resized

    return [
        int(round(offset_x + (x1 - crop_x1) * scale)),
        int(round(offset_y + (y1 - crop_y1) * scale)),
        int(round(offset_x + (x2 - crop_x1) * scale)),
        int(round(offset_y + (y2 - crop_y1) * scale)),
    ]


def build_visual_prompt_profile(
    annotation_path: Path,
    examples_per_class: int = 3,
    tile_size: int = 384,
    padding_ratio: float = 0.12,
) -> VisualPromptProfile:
    if examples_per_class < 1:
        raise ValueError("examples_per_class must be at least 1")
    annotation_path = annotation_path.expanduser().resolve()
    payload = load_annotation_payload(annotation_path)
    class_names = [name for name in DEFAULT_VISUAL_CLASSES if name in payload.get("classes", [])]
    candidates = _collect_candidates(payload, annotation_path, class_names)
    selected_by_class = {
        class_name: _select_examples(candidates[class_name], examples_per_class) for class_name in class_names
    }
    missing = [name for name, selected in selected_by_class.items() if not selected]
    if missing:
        raise ValueError(f"No usable annotations for: {', '.join(missing)}")

    columns = max(len(selected) for selected in selected_by_class.values())
    board = np.full((len(class_names) * tile_size, columns * tile_size, 3), 114, dtype=np.uint8)
    bboxes: list[list[int]] = []
    class_ids: list[int] = []
    selected_examples: list[dict[str, object]] = []
    for class_id, class_name in enumerate(class_names):
        for column, candidate in enumerate(selected_by_class[class_name]):
            bbox = _place_example(
                board,
                candidate,
                tile_left=column * tile_size,
                tile_top=class_id * tile_size,
                tile_size=tile_size,
                padding_ratio=padding_ratio,
            )
            bboxes.append(bbox)
            class_ids.append(class_id)
            selected_examples.append(
                {
                    "class": class_name,
                    "image": candidate["image"],
                    "source_bbox": candidate["bbox"],
                    "profile_bbox": bbox,
                    "relative_area": candidate["relative_area"],
                }
            )
    return VisualPromptProfile(board, bboxes, class_ids, class_names, selected_examples)


def save_visual_prompt_profile(profile: VisualPromptProfile, output_dir: Path) -> tuple[Path, Path]:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / "reference_board.jpg"
    metadata_path = output_dir / "visual_prompt_profile.json"
    if not cv2.imwrite(str(image_path), profile.image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"Could not write visual prompt reference board: {image_path}")
    metadata = {
        "schema_version": 1,
        "class_names": profile.class_names,
        "bboxes": profile.bboxes,
        "class_ids": profile.class_ids,
        "selected_examples": profile.selected_examples,
        "reference_board": str(image_path),
        "board_width": int(profile.image.shape[1]),
        "board_height": int(profile.image.shape[0]),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return image_path, metadata_path
