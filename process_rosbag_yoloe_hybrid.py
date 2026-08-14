from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import cast

import torch
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
from ultralytics import YOLOE
from ultralytics.engine.results import Results

import process_rosbag_yolo26 as common
from process_rosbag_yoloe_visual import load_reference_selection, prepare_visual_embeddings


LOGGER = logging.getLogger("rosbag_yoloe_hybrid")
BASE_TEXT_CLASSES = ["person", "car", "traffic cone"]
ELEVATOR_CONTEXT_PROMPTS = ["elevator number display"]
TEXT_CLASSES = [*BASE_TEXT_CLASSES, *ELEVATOR_CONTEXT_PROMPTS]
TEXT_OUTPUT_CLASSES: list[str | None] = [*BASE_TEXT_CLASSES, None]
VISUAL_CLASSES = ["water dispenser", "elevator door"]
VISUAL_OUTPUT_MAP = {"water dispenser": "water dispenser", "elevator door": "elevator entrance"}
OUTPUT_CLASSES = ["person", "car", "water dispenser", "traffic cone", "elevator entrance"]
HYBRID_FLOOR_TEXT_CLASSES = [*BASE_TEXT_CLASSES, *common.FLOOR_PROMPTS, *ELEVATOR_CONTEXT_PROMPTS]
HYBRID_FLOOR_TEXT_OUTPUT_CLASSES: list[str | None] = [
    *BASE_TEXT_CLASSES,
    *("floor" for _ in common.FLOOR_PROMPTS),
    None,
]
HYBRID_FLOOR_OUTPUT_CLASSES = [*OUTPUT_CLASSES, "floor"]
PHASE_NAMES = common.PHASE_NAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run five-class YOLOE Text + Visual Prompt inference on ROS2 bags.")
    parser.add_argument("bag_dirs", type=Path, nargs="+")
    parser.add_argument("--annotations", type=Path, default=Path("reference_photos/visual_prompts.json"))
    parser.add_argument(
        "--reference-selection",
        type=Path,
        default=Path("visual_prompt_profiles/reference_evaluation.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--weights", default="yoloe-26s-seg.pt")
    parser.add_argument("--topic", default=common.DEFAULT_TOPIC)
    parser.add_argument("--device", default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for person, car, and traffic cone.")
    parser.add_argument(
        "--elevator-text-conf",
        type=float,
        default=0.15,
        help="Confidence threshold for hidden elevator number/direction context prompts.",
    )
    parser.add_argument(
        "--visual-conf",
        type=float,
        default=None,
        help="Override both Visual class thresholds; default uses reference evaluation values.",
    )
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--start-frame", type=int, default=0, help="Skip image messages before processing.")
    parser.add_argument(
        "--visual-interval",
        type=int,
        default=5,
        help="Run both Visual Prompt passes every N frames and reuse the latest result between refreshes.",
    )
    parser.add_argument(
        "--min-box-area-pct",
        type=float,
        default=0.20,
        help="Remove boxes smaller than this percentage of the full image area. 0 disables filtering.",
    )
    parser.add_argument("--same-class-iou", type=float, default=0.70)
    parser.add_argument("--cross-class-iou", type=float, default=0.90)
    parser.add_argument(
        "--elevator-gate-iou",
        type=float,
        default=0.0,
        help="Optional context/Visual overlap. 0 uses same-frame confirmation, which is the validated default.",
    )
    parser.add_argument(
        "--disable-elevator-text-gate",
        action="store_true",
        help="Keep Visual elevator detections without Text Prompt confirmation.",
    )
    parser.add_argument(
        "--include-floor",
        action="store_true",
        help="Add floor aliases to the Text branch and emit a sixth floor output class.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def hybrid_output_name(weights: str, include_floor: bool = False) -> str:
    suffix = "hybrid_floor" if include_floor else "hybrid"
    return f"{Path(weights).stem or 'yoloe'}_{suffix}_output"


def resolve_hybrid_configuration(include_floor: bool) -> tuple[list[str], list[str | None], list[str]]:
    if include_floor:
        return HYBRID_FLOOR_TEXT_CLASSES, HYBRID_FLOOR_TEXT_OUTPUT_CLASSES, HYBRID_FLOOR_OUTPUT_CLASSES
    return TEXT_CLASSES, TEXT_OUTPUT_CLASSES, OUTPUT_CLASSES


def resolve_output_dir(
    bag_dir: Path,
    output_root: Path | None,
    job_index: int,
    job_count: int,
    weights: str,
    include_floor: bool = False,
) -> Path:
    output_name = hybrid_output_name(weights, include_floor)
    if output_root is None:
        output_dir = bag_dir / output_name
    elif job_count == 1:
        output_dir = output_root.expanduser().resolve()
    else:
        output_dir = output_root.expanduser().resolve() / f"{job_index:03d}_{bag_dir.name}_{output_name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _box_iou(box_a: torch.Tensor, box_b: torch.Tensor) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _box_intersection_over_smaller(box_a: torch.Tensor, box_b: torch.Tensor) -> float:
    """Measure containment/proximity without penalizing a small context box inside a large entrance box."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    smaller = min(area_a, area_b)
    return intersection / smaller if smaller > 0 else 0.0


def overlap_filter_indices(
    boxes: torch.Tensor,
    same_class_iou: float,
    cross_class_iou: float,
) -> list[int]:
    """Keep higher-confidence boxes while filtering duplicate same/cross-class predictions."""
    if not len(boxes):
        return []
    cpu_boxes = boxes.detach().cpu()
    order = sorted(range(len(cpu_boxes)), key=lambda index: float(cpu_boxes[index, 4]), reverse=True)
    kept: list[int] = []
    for candidate in order:
        candidate_class = int(cpu_boxes[candidate, 5])
        duplicate = False
        for existing in kept:
            existing_class = int(cpu_boxes[existing, 5])
            threshold = same_class_iou if candidate_class == existing_class else cross_class_iou
            if _box_iou(cpu_boxes[candidate, :4], cpu_boxes[existing, :4]) >= threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


def filter_small_boxes(result: Results, frame_shape: tuple[int, ...], min_box_area_pct: float) -> Results:
    """Remove detections whose box occupies less than the requested percentage of the image."""
    if result.boxes is None or not len(result.boxes) or min_box_area_pct <= 0:
        return result
    frame_area = float(frame_shape[0] * frame_shape[1])
    minimum_area = frame_area * min_box_area_pct / 100.0
    xyxy = result.boxes.xyxy
    areas = (xyxy[:, 2] - xyxy[:, 0]).clamp(min=0) * (xyxy[:, 3] - xyxy[:, 1]).clamp(min=0)
    keep = torch.nonzero(areas >= minimum_area, as_tuple=False).flatten().cpu().tolist()
    filtered = result[keep]
    filtered.speed = dict(result.speed)
    return filtered


def filter_class_confidence(result: Results, thresholds: dict[int, float]) -> Results:
    """Apply a separate confidence threshold to each Text Prompt class."""
    if result.boxes is None or not len(result.boxes):
        return result
    keep = [
        index
        for index, (confidence, class_id) in enumerate(
            zip(result.boxes.conf.detach().cpu().tolist(), result.boxes.cls.int().detach().cpu().tolist())
        )
        if float(confidence) >= float(thresholds[int(class_id)])
    ]
    filtered = result[keep]
    filtered.speed = dict(result.speed)
    return filtered


def gate_visual_result_with_text(
    visual_result: Results,
    text_result: Results,
    text_class_ids: list[int],
    minimum_overlap: float,
) -> Results:
    """Keep Visual entrances only when a hidden elevator-number context is present in the frame."""
    if visual_result.boxes is None or not len(visual_result.boxes):
        return visual_result
    text_boxes = []
    if text_result.boxes is not None and len(text_result.boxes):
        text_boxes = [
            box
            for box, class_id in zip(text_result.boxes.xyxy, text_result.boxes.cls.int())
            if int(class_id) in text_class_ids
        ]
    if minimum_overlap <= 0:
        keep = list(range(len(visual_result.boxes))) if text_boxes else []
    else:
        keep = [
            index
            for index, visual_box in enumerate(visual_result.boxes.xyxy)
            if any(
                _box_intersection_over_smaller(visual_box, text_box) >= minimum_overlap
                for text_box in text_boxes
            )
        ]
    filtered = visual_result[keep]
    filtered.speed = dict(visual_result.speed)
    return filtered


def reuse_result_on_frame(result: Results, frame) -> Results:
    """Reuse a recent Visual Prompt result without charging its old model timing again."""
    boxes = result.boxes.data.clone() if result.boxes is not None and len(result.boxes) else None
    masks = result.masks.data.clone() if result.masks is not None and len(result.masks.data) else None
    return Results(
        orig_img=frame,
        path="rosbag_frame",
        names=result.names,
        boxes=boxes,
        masks=masks,
        speed={name: 0.0 for name in PHASE_NAMES},
    )


def merge_hybrid_results(
    frame,
    text_result: Results,
    visual_results: dict[str, Results],
    same_class_iou: float,
    cross_class_iou: float,
    text_output_classes: list[str | None] | None = None,
    output_classes: list[str] | None = None,
) -> Results:
    box_parts: list[torch.Tensor] = []
    mask_parts: list[torch.Tensor] = []
    all_nonempty_results_have_masks = True
    speed = {name: 0.0 for name in PHASE_NAMES}

    text_output_classes = text_output_classes or TEXT_OUTPUT_CLASSES
    output_classes = output_classes or OUTPUT_CLASSES
    output_class_ids = {name: index for index, name in enumerate(output_classes)}
    sources: list[tuple[Results, dict[int, int]]] = [
        (
            text_result,
            {
                index: output_class_ids[name]
                for index, name in enumerate(text_output_classes)
                if name is not None
            },
        )
    ]
    sources.extend(
        (visual_results[class_name], {0: output_class_ids[VISUAL_OUTPUT_MAP[class_name]]})
        for class_name in VISUAL_CLASSES
    )

    for result, class_mapping in sources:
        for phase in PHASE_NAMES:
            speed[phase] += float(result.speed.get(phase, 0.0) or 0.0)
        if result.boxes is None or not len(result.boxes):
            continue
        keep_source = [
            index
            for index, class_id in enumerate(result.boxes.cls.int().cpu().tolist())
            if class_id in class_mapping
        ]
        if not keep_source:
            continue
        boxes = result.boxes.data[keep_source].clone()
        remapped = [class_mapping[int(class_id)] for class_id in boxes[:, -1].int().cpu().tolist()]
        boxes[:, -1] = boxes.new_tensor(remapped)
        box_parts.append(boxes)
        if result.masks is not None and len(result.masks.data) == len(result.boxes):
            mask_parts.append(result.masks.data[keep_source])
        else:
            all_nonempty_results_have_masks = False

    if not box_parts:
        return Results(
            orig_img=frame,
            path="rosbag_frame",
            names=dict(enumerate(output_classes)),
            boxes=None,
            masks=None,
            speed=speed,
        )

    boxes = torch.cat(box_parts, dim=0)
    masks = torch.cat(mask_parts, dim=0) if all_nonempty_results_have_masks else None
    keep = overlap_filter_indices(boxes, same_class_iou, cross_class_iou)
    boxes = boxes[keep]
    if masks is not None:
        masks = masks[keep]
    return Results(
        orig_img=frame,
        path="rosbag_frame",
        names=dict(enumerate(output_classes)),
        boxes=boxes,
        masks=masks,
        speed=speed,
    )


def _blank_phase_totals() -> dict[str, float]:
    return {name: 0.0 for name in PHASE_NAMES}


def _add_result_speed(totals: dict[str, float], result: Results) -> None:
    for phase in PHASE_NAMES:
        totals[phase] += float(result.speed.get(phase, 0.0) or 0.0)


def process_one_bag(
    args: argparse.Namespace,
    bag_dir: Path,
    output_dir: Path,
    model: YOLOE,
    text_embeddings: torch.Tensor,
    references: list[dict[str, object]],
    visual_embeddings: dict[str, torch.Tensor],
    device: str,
    setup_seconds: dict[str, float],
    text_classes: list[str],
    text_output_classes: list[str | None],
    output_classes: list[str],
) -> Path:
    visual_thresholds = {
        str(reference["class"]): float(
            args.visual_conf if getattr(args, "visual_conf", None) is not None else reference["confidence"]
        )
        for reference in references
    }
    elevator_text_conf = float(getattr(args, "elevator_text_conf", 0.15))
    text_thresholds = {
        index: elevator_text_conf if prompt in ELEVATOR_CONTEXT_PROMPTS else float(args.conf)
        for index, prompt in enumerate(text_classes)
    }
    same_class_iou = float(getattr(args, "same_class_iou", 0.70))
    cross_class_iou = float(getattr(args, "cross_class_iou", 0.90))
    visual_interval = max(1, int(getattr(args, "visual_interval", 5)))
    min_box_area_pct = max(0.0, float(getattr(args, "min_box_area_pct", 0.20)))
    elevator_text_gate = not bool(getattr(args, "disable_elevator_text_gate", False))
    elevator_gate_iou = max(0.0, float(getattr(args, "elevator_gate_iou", 0.0)))
    elevator_context_ids = [text_classes.index(prompt) for prompt in ELEVATOR_CONTEXT_PROMPTS]
    detection_path = output_dir / "detection.mp4"
    segmentation_path = output_dir / "segmentation.mp4"
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    frame_count = 0
    source_frame_index = 0
    frames_with_detections = 0
    counts: Counter[str] = Counter()
    phase_totals = _blank_phase_totals()
    visual_refresh_frames = 0
    visual_reused_frames = 0
    visual_result_cache: dict[str, Results] = {}
    pass_phase_totals = {
        "text": _blank_phase_totals(),
        "visual_water_dispenser": _blank_phase_totals(),
        "visual_elevator_door": _blank_phase_totals(),
    }
    start = time.perf_counter()

    with AnyReader([bag_dir], default_typestore=typestore) as reader:
        connections = common.make_connection_list(reader, args.topic)
        detection_writer = None
        segmentation_writer = None
        try:
            for connection, _, rawdata in reader.messages(connections=connections):
                if source_frame_index < max(0, int(getattr(args, "start_frame", 0))):
                    source_frame_index += 1
                    continue
                source_frame_index += 1
                message = reader.deserialize(rawdata, connection.msgtype)
                frame = common.decode_compressed_image(message)
                if detection_writer is None:
                    height, width = frame.shape[:2]
                    detection_writer = common.open_video_writer(detection_path, args.fps, width, height)
                    segmentation_writer = common.open_video_writer(segmentation_path, args.fps, width, height)

                model.set_classes(text_classes, text_embeddings)
                text_result = cast(
                    Results,
                    model.predict(
                        frame,
                        stream=False,
                        device=device,
                        imgsz=args.imgsz,
                        conf=min(float(args.conf), elevator_text_conf),
                        verbose=False,
                    )[0],
                )
                text_result = filter_class_confidence(text_result, text_thresholds)
                text_result_for_elevator_gate = text_result
                text_result = filter_small_boxes(text_result, frame.shape, min_box_area_pct)
                _add_result_speed(pass_phase_totals["text"], text_result)

                visual_results: dict[str, Results] = {}
                refresh_visual = frame_count % visual_interval == 0 or len(visual_result_cache) != len(VISUAL_CLASSES)
                if refresh_visual:
                    visual_refresh_frames += 1
                    for class_name in VISUAL_CLASSES:
                        model.set_classes([class_name], visual_embeddings[class_name])
                        visual_result = cast(
                            Results,
                            model.predict(
                                frame,
                                stream=False,
                                device=device,
                                imgsz=args.imgsz,
                                conf=visual_thresholds[class_name],
                                verbose=False,
                            )[0],
                        )
                        visual_result = filter_small_boxes(visual_result, frame.shape, min_box_area_pct)
                        visual_results[class_name] = visual_result
                        visual_result_cache[class_name] = visual_result
                        pass_key = "visual_" + class_name.replace(" ", "_")
                        _add_result_speed(pass_phase_totals[pass_key], visual_result)
                else:
                    visual_reused_frames += 1
                    visual_results = {
                        class_name: reuse_result_on_frame(visual_result_cache[class_name], frame)
                        for class_name in VISUAL_CLASSES
                    }

                if elevator_text_gate:
                    visual_results["elevator door"] = gate_visual_result_with_text(
                        visual_results["elevator door"],
                        text_result_for_elevator_gate,
                        elevator_context_ids,
                        elevator_gate_iou,
                    )

                merged = merge_hybrid_results(
                    frame,
                    text_result,
                    visual_results,
                    same_class_iou,
                    cross_class_iou,
                    text_output_classes,
                    output_classes,
                )
                if "floor" in output_classes:
                    merged = common.merge_and_close_floor_masks(merged)
                for phase in PHASE_NAMES:
                    phase_totals[phase] += float(merged.speed.get(phase, 0.0) or 0.0)
                if merged.boxes is not None and len(merged.boxes):
                    frames_with_detections += 1
                    for class_id in merged.boxes.cls.int().cpu().tolist():
                        counts[output_classes[class_id]] += 1

                detection_writer.write(merged.plot(boxes=True, masks=False, labels=True, conf=True))
                segmentation_writer.write(merged.plot(boxes=True, masks=True, labels=True, conf=True))
                frame_count += 1
                if frame_count % 50 == 0:
                    elapsed = time.perf_counter() - start
                    LOGGER.info(
                        "Processed %d frames | overall %.2f FPS | combined inference %.3f ms/frame (%.2f FPS)",
                        frame_count,
                        frame_count / elapsed if elapsed else 0.0,
                        phase_totals["inference"] / frame_count,
                        common.phase_fps(frame_count, phase_totals["inference"]),
                    )
                if args.max_frames and frame_count >= args.max_frames:
                    LOGGER.info("Stopped after %d frames due to Max frames", frame_count)
                    break
        finally:
            if detection_writer is not None:
                detection_writer.release()
            if segmentation_writer is not None:
                segmentation_writer.release()

    elapsed = time.perf_counter() - start
    model_pipeline_ms = sum(phase_totals.values())
    timing = {
        "overall": {
            "total_seconds": elapsed,
            "average_ms_per_frame": elapsed * 1000 / frame_count if frame_count else 0.0,
            "fps": frame_count / elapsed if elapsed else 0.0,
        },
        **{
            phase: {
                "total_seconds": phase_totals[phase] / 1000,
                "average_ms_per_frame": phase_totals[phase] / frame_count if frame_count else 0.0,
                "fps": common.phase_fps(frame_count, phase_totals[phase]),
            }
            for phase in PHASE_NAMES
        },
        "model_pipeline": {
            "total_seconds": model_pipeline_ms / 1000,
            "average_ms_per_frame": model_pipeline_ms / frame_count if frame_count else 0.0,
            "fps": common.phase_fps(frame_count, model_pipeline_ms),
        },
        "passes": {
            pass_name: {
                phase: {
                    "total_seconds": totals[phase] / 1000,
                    "average_ms_per_frame": totals[phase] / frame_count if frame_count else 0.0,
                    "fps": common.phase_fps(frame_count, totals[phase]),
                }
                for phase in PHASE_NAMES
            }
            for pass_name, totals in pass_phase_totals.items()
        },
    }
    report = {
        "schema_version": 1,
        "mode": "hybrid_text_visual_prompt_floor" if "floor" in output_classes else "hybrid_text_visual_prompt",
        "bag_directory": str(bag_dir),
        "output_directory": str(output_dir),
        "weights": args.weights,
        "text_classes": text_classes,
        "text_prompt_mapping": dict(zip(text_classes, text_output_classes)),
        "visual_classes": VISUAL_CLASSES,
        "output_classes": output_classes,
        "text_confidence": float(args.conf),
        "elevator_text_confidence": elevator_text_conf,
        "elevator_text_gate": {
            "enabled": elevator_text_gate,
            "context_prompts": ELEVATOR_CONTEXT_PROMPTS,
            "strategy": "same_frame" if elevator_gate_iou <= 0 else "intersection_over_smaller",
            "minimum_intersection_over_smaller": elevator_gate_iou,
        },
        "visual_references": [
            {
                "class": reference["class"],
                "image": reference["image"],
                "bbox": reference["bbox"],
                "examples": [
                    {"image": example["image"], "bbox": example["bbox"]}
                    for example in reference.get("examples", [reference])
                ],
                "confidence": visual_thresholds[str(reference["class"])],
                "validation_metrics": reference.get("validation_metrics", {}),
            }
            for reference in references
        ],
        "overlap_filter": {"same_class_iou": same_class_iou, "cross_class_iou": cross_class_iou},
        "visual_schedule": {
            "interval": visual_interval,
            "refresh_frames": visual_refresh_frames,
            "reused_frames": visual_reused_frames,
        },
        "minimum_box_area": {
            "percent_of_image": min_box_area_pct,
            "fraction_of_image": min_box_area_pct / 100.0,
        },
        "setup_seconds": setup_seconds,
        "frames": frame_count,
        "start_frame": max(0, int(getattr(args, "start_frame", 0))),
        "frames_with_detections": frames_with_detections,
        "detections_by_class": {name: counts[name] for name in output_classes},
        "timing": timing,
        "outputs": {"detection_video": str(detection_path), "segmentation_video": str(segmentation_path)},
    }
    (output_dir / "performance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info(
        "Finished %s: %d frames | Visual refresh/reuse %d/%d | overall %.2f FPS | "
        "model pipeline %.2f FPS | detections %s",
        bag_dir.name,
        frame_count,
        visual_refresh_frames,
        visual_reused_frames,
        timing["overall"]["fps"],
        timing["model_pipeline"]["fps"],
        ", ".join(f"{name}={counts[name]}" for name in output_classes),
    )
    return output_dir


def process_bags(args: argparse.Namespace) -> common.BatchProcessResult:
    bag_dirs = [Path(path).expanduser().resolve() for path in args.bag_dirs]
    if not bag_dirs:
        raise ValueError("At least one rosbag folder is required.")
    device = common.infer_device(args.device)
    include_floor = bool(getattr(args, "include_floor", False) or getattr(args, "mode", "") == "hybrid_floor")
    text_classes, text_output_classes, output_classes = resolve_hybrid_configuration(include_floor)
    _, references = load_reference_selection(Path(args.annotations), Path(args.reference_selection))
    LOGGER.info("Hybrid mode: Text [%s] + Visual [%s]", ", ".join(text_classes), ", ".join(VISUAL_CLASSES))
    LOGGER.info("Device: %s", device)
    LOGGER.info("Loading YOLOE model once for %d bag(s)", len(bag_dirs))
    model = YOLOE(common.resolve_weight_path(args.weights))

    text_setup_start = time.perf_counter()
    text_embeddings = model.get_text_pe(text_classes).detach().clone()
    text_setup_seconds = time.perf_counter() - text_setup_start
    visual_embeddings, visual_setup_seconds = prepare_visual_embeddings(model, references, device, args.imgsz)
    setup_seconds = {"text_prompt": text_setup_seconds, "visual_prompt": visual_setup_seconds}
    LOGGER.info(
        "Prompt setup completed: Text %.3f seconds, Visual %.3f seconds",
        text_setup_seconds,
        visual_setup_seconds,
    )

    output_root = Path(args.output_dir) if args.output_dir is not None else None
    outputs: list[Path] = []
    failures: list[tuple[Path, str]] = []
    for index, raw_bag_dir in enumerate(bag_dirs, start=1):
        LOGGER.info("========== Hybrid batch job %d/%d: %s ==========", index, len(bag_dirs), raw_bag_dir.name)
        try:
            bag_dir = common.ensure_bag_dir(raw_bag_dir)
            output_dir = resolve_output_dir(
                bag_dir, output_root, index, len(bag_dirs), args.weights, include_floor
            )
            outputs.append(
                process_one_bag(
                    args,
                    bag_dir,
                    output_dir,
                    model,
                    text_embeddings,
                    references,
                    visual_embeddings,
                    device,
                    setup_seconds,
                    text_classes,
                    text_output_classes,
                    output_classes,
                )
            )
        except Exception as exc:  # noqa: BLE001
            failures.append((raw_bag_dir, str(exc)))
            LOGGER.error("Hybrid bag failed: %s | %s", raw_bag_dir, exc)

    if output_root is not None:
        root = output_root.expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        reports = [json.loads((path / "performance.json").read_text(encoding="utf-8")) for path in outputs]
        summary = {
            "schema_version": 1,
            "mode": "hybrid_text_visual_prompt_floor" if include_floor else "hybrid_text_visual_prompt",
            "requested_bags": len(bag_dirs),
            "succeeded": len(outputs),
            "failed": len(failures),
            "failures": [{"bag_directory": str(path), "error": message} for path, message in failures],
            "results": reports,
        }
        (root / "batch_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return common.BatchProcessResult(tuple(outputs), tuple(failures))


def main() -> None:
    args = parse_args()
    common.setup_logging(args.verbose)
    LOGGER.setLevel(logging.DEBUG if args.verbose else logging.INFO)
    result = process_bags(args)
    if result.failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
