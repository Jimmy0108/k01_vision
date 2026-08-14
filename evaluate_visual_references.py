from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

from process_rosbag_yolo26 import infer_device, resolve_weight_path
from visual_prompt_profile import DEFAULT_VISUAL_CLASSES, load_annotation_payload


LOGGER = logging.getLogger("evaluate_visual_references")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select robust single-image YOLOE Visual Prompt references.")
    parser.add_argument("--annotations", type=Path, default=Path("reference_photos/visual_prompts.json"))
    parser.add_argument("--weights", default="yoloe-26s-seg.pt")
    parser.add_argument("--device", default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-candidates", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("visual_prompt_profiles/reference_evaluation.json"))
    return parser.parse_args()


def box_iou(box_a: list[float], box_b: list[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_counts(predictions: list[list[float]], ground_truth: list[list[float]], iou_threshold: float = 0.5) -> tuple[int, int, int]:
    matched_gt: set[int] = set()
    true_positive = 0
    for prediction in sorted(predictions, key=lambda item: item[4], reverse=True):
        best_index = -1
        best_iou = 0.0
        for index, truth in enumerate(ground_truth):
            if index in matched_gt:
                continue
            overlap = box_iou(prediction[:4], truth)
            if overlap > best_iou:
                best_index, best_iou = index, overlap
        if best_index >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_index)
            true_positive += 1
    false_positive = len(predictions) - true_positive
    false_negative = len(ground_truth) - true_positive
    return true_positive, false_positive, false_negative


def metrics(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def collect_candidates(payload: dict[str, object], class_name: str, maximum: int) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    for image_name, record in payload["images"].items():
        width, height = int(record["width"]), int(record["height"])
        for object_index, obj in enumerate(record.get("objects", [])):
            if obj.get("class") != class_name:
                continue
            x1, y1, x2, y2 = [int(value) for value in obj["bbox"]]
            candidates.append(
                {
                    "image": image_name,
                    "object_index": object_index,
                    "bbox": [x1, y1, x2, y2],
                    "relative_area": (x2 - x1) * (y2 - y1) / max(1, width * height),
                }
            )
    candidates.sort(key=lambda item: float(item["relative_area"]), reverse=True)
    unique_images: list[dict[str, object]] = []
    used: set[str] = set()
    for candidate in candidates:
        if str(candidate["image"]) in used:
            continue
        unique_images.append(candidate)
        used.add(str(candidate["image"]))
        if len(unique_images) >= maximum:
            break
    return unique_images


def evaluate(args: argparse.Namespace) -> dict[str, object]:
    annotation_path = args.annotations.expanduser().resolve()
    payload = load_annotation_payload(annotation_path)
    source_folder = Path(str(payload.get("source_folder") or annotation_path.parent)).expanduser().resolve()
    device = infer_device(args.device)
    model = YOLOE(resolve_weight_path(args.weights))
    thresholds = (0.10, 0.20, 0.25, 0.40, 0.50)
    report: dict[str, object] = {
        "schema_version": 1,
        "weights": args.weights,
        "device": device,
        "imgsz": args.imgsz,
        "iou_threshold": 0.5,
        "confidence_thresholds": list(thresholds),
        "classes": {},
        "selected_references": {},
    }

    all_image_names = list(payload["images"])
    for class_name in DEFAULT_VISUAL_CLASSES:
        candidate_reports: list[dict[str, object]] = []
        candidates = collect_candidates(payload, class_name, args.max_candidates)
        LOGGER.info("Evaluating %d reference candidate(s) for %s", len(candidates), class_name)
        for candidate in candidates:
            reference_path = source_folder / str(candidate["image"])
            visual_prompts = {"bboxes": [candidate["bbox"]], "cls": [0]}
            model.predict(
                source=str(reference_path),
                refer_image=str(reference_path),
                visual_prompts=visual_prompts,
                predictor=YOLOEVPSegPredictor,
                device=device,
                imgsz=args.imgsz,
                conf=0.10,
                verbose=False,
            )
            embedding = model.model.pe.detach().clone()
            model.set_classes([class_name], embedding)

            validation_names = [name for name in all_image_names if name != candidate["image"]]
            results = model.predict(
                [str(source_folder / name) for name in validation_names],
                stream=False,
                device=device,
                imgsz=args.imgsz,
                conf=0.10,
                verbose=False,
            )
            counts_by_threshold = {threshold: [0, 0, 0] for threshold in thresholds}
            for image_name, result in zip(validation_names, results):
                truth = [
                    [float(value) for value in obj["bbox"]]
                    for obj in payload["images"][image_name].get("objects", [])
                    if obj.get("class") == class_name
                ]
                predictions: list[list[float]] = []
                if result.boxes is not None:
                    xyxy = result.boxes.xyxy.cpu().tolist()
                    confidence = result.boxes.conf.cpu().tolist()
                    predictions = [box + [float(score)] for box, score in zip(xyxy, confidence)]
                for threshold in thresholds:
                    selected = [prediction for prediction in predictions if prediction[4] >= threshold]
                    tp, fp, fn = match_counts(selected, truth)
                    counts_by_threshold[threshold][0] += tp
                    counts_by_threshold[threshold][1] += fp
                    counts_by_threshold[threshold][2] += fn

            threshold_metrics = {
                f"{threshold:.2f}": metrics(*counts) for threshold, counts in counts_by_threshold.items()
            }
            best_threshold = max(
                thresholds,
                key=lambda threshold: (
                    threshold_metrics[f"{threshold:.2f}"]["f1"],
                    threshold_metrics[f"{threshold:.2f}"]["precision"],
                    threshold,
                ),
            )
            candidate_report = {
                **candidate,
                "metrics": threshold_metrics,
                "best_threshold": best_threshold,
                "best_metrics": threshold_metrics[f"{best_threshold:.2f}"],
            }
            candidate_reports.append(candidate_report)
            LOGGER.info(
                "%s %s: F1@0.50=%.3f P=%.3f R=%.3f",
                class_name,
                candidate["image"],
                threshold_metrics["0.50"]["f1"],
                threshold_metrics["0.50"]["precision"],
                threshold_metrics["0.50"]["recall"],
            )

        candidate_reports.sort(
            key=lambda item: (
                item["best_metrics"]["f1"],
                item["best_metrics"]["precision"],
                item["best_metrics"]["recall"],
                item["best_threshold"],
            ),
            reverse=True,
        )
        report["classes"][class_name] = candidate_reports
        if candidate_reports:
            best = candidate_reports[0]
            report["selected_references"][class_name] = {
                "image": best["image"],
                "object_index": best["object_index"],
                "bbox": best["bbox"],
                "recommended_confidence": best["best_threshold"],
                "validation_metrics": best["best_metrics"],
            }

    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("Wrote reference evaluation: %s", output_path)
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    evaluate(parse_args())


if __name__ == "__main__":
    main()
