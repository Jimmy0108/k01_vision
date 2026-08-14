from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import cast

import cv2
import torch
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
from ultralytics import YOLOE
from ultralytics.engine.results import Results
from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

import process_rosbag_yolo26 as common
from visual_prompt_profile import load_annotation_payload


LOGGER = logging.getLogger("rosbag_yoloe_visual")
PHASE_NAMES = common.PHASE_NAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run class-isolated YOLOE Visual Prompt inference on ROS2 bags.")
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
    parser.add_argument("--conf", type=float, default=None, help="Override all per-class confidence thresholds.")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Skip this many image messages before processing; useful for focused Visual Prompt diagnostics.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def load_reference_selection(annotation_path: Path, selection_path: Path) -> tuple[Path, list[dict[str, object]]]:
    annotation_path = annotation_path.expanduser().resolve()
    payload = load_annotation_payload(annotation_path)
    source_folder = Path(str(payload.get("source_folder") or annotation_path.parent)).expanduser().resolve()
    selection = json.loads(selection_path.expanduser().resolve().read_text(encoding="utf-8"))
    selected_references = selection.get("selected_references", {})
    references: list[dict[str, object]] = []
    for class_name in ("water dispenser", "elevator door"):
        item = selected_references.get(class_name)
        if not isinstance(item, dict):
            raise ValueError(f"Reference selection is missing class: {class_name}")
        raw_examples = item.get("references")
        if raw_examples is None:
            raw_examples = [item]
        if not isinstance(raw_examples, list) or not raw_examples:
            raise ValueError(f"Reference selection has no examples for class: {class_name}")
        examples: list[dict[str, object]] = []
        for raw_example in raw_examples:
            if not isinstance(raw_example, dict):
                raise ValueError(f"Invalid reference example for class: {class_name}")
            image_name = str(raw_example["image"])
            bbox = [int(value) for value in raw_example["bbox"]]
            image_path = source_folder / image_name
            if not image_path.is_file():
                raise FileNotFoundError(f"Reference image not found: {image_path}")
            examples.append({"image": image_name, "image_path": image_path, "bbox": bbox})
        primary = examples[0]
        references.append(
            {
                "class": class_name,
                "image": primary["image"],
                "image_path": primary["image_path"],
                "bbox": primary["bbox"],
                "examples": examples,
                "confidence": float(item.get("recommended_confidence", 0.5)),
                "validation_metrics": item.get("validation_metrics", {}),
            }
        )
    return source_folder, references


def prepare_visual_embeddings(
    model: YOLOE,
    references: list[dict[str, object]],
    device: str,
    imgsz: int,
) -> tuple[dict[str, torch.Tensor], float]:
    embeddings: dict[str, torch.Tensor] = {}
    start = time.perf_counter()
    for reference in references:
        example_embeddings: list[torch.Tensor] = []
        examples = cast(list[dict[str, object]], reference.get("examples") or [reference])
        for example in examples:
            image_path = str(example["image_path"])
            visual_prompts = {"bboxes": [example["bbox"]], "cls": [0]}
            model.predict(
                source=image_path,
                refer_image=image_path,
                visual_prompts=visual_prompts,
                predictor=YOLOEVPSegPredictor,
                device=device,
                imgsz=imgsz,
                conf=0.01,
                verbose=False,
            )
            example_embeddings.append(model.model.pe.detach().clone())
        embeddings[str(reference["class"])] = torch.stack(example_embeddings).mean(dim=0)
        LOGGER.info(
            "Prepared Visual Prompt: %s from %d reference example(s)",
            reference["class"],
            len(example_embeddings),
        )
    return embeddings, time.perf_counter() - start


def merge_class_results(frame, class_results: list[Results], class_names: list[str]) -> Results:
    box_parts: list[torch.Tensor] = []
    mask_parts: list[torch.Tensor] = []
    speed = {name: 0.0 for name in PHASE_NAMES}
    for class_id, result in enumerate(class_results):
        for name in PHASE_NAMES:
            speed[name] += float(result.speed.get(name, 0.0) or 0.0)
        if result.boxes is None or not len(result.boxes):
            continue
        boxes = result.boxes.data.clone()
        boxes[:, -1] = class_id
        box_parts.append(boxes)
        if result.masks is not None:
            mask_parts.append(result.masks.data)

    boxes = torch.cat(box_parts, dim=0) if box_parts else None
    masks = torch.cat(mask_parts, dim=0) if mask_parts and len(mask_parts) == len(box_parts) else None
    return Results(
        orig_img=frame,
        path="rosbag_frame",
        names=dict(enumerate(class_names)),
        boxes=boxes,
        masks=masks,
        speed=speed,
    )


def visual_output_name(weights: str) -> str:
    return f"{Path(weights).stem or 'yoloe'}_visual_output"


def resolve_output_dir(
    bag_dir: Path,
    output_root: Path | None,
    job_index: int,
    job_count: int,
    weights: str,
) -> Path:
    output_name = visual_output_name(weights)
    if output_root is None:
        output_dir = bag_dir / output_name
    elif job_count == 1:
        output_dir = output_root.expanduser().resolve()
    else:
        output_dir = output_root.expanduser().resolve() / f"{job_index:03d}_{bag_dir.name}_{output_name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def process_one_bag(
    args: argparse.Namespace,
    bag_dir: Path,
    output_dir: Path,
    model: YOLOE,
    references: list[dict[str, object]],
    embeddings: dict[str, torch.Tensor],
    device: str,
    setup_seconds: float,
) -> Path:
    class_names = [str(reference["class"]) for reference in references]
    thresholds = {
        str(reference["class"]): float(args.conf if args.conf is not None else reference["confidence"])
        for reference in references
    }
    detection_path = output_dir / "detection.mp4"
    segmentation_path = output_dir / "segmentation.mp4"
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    frame_count = 0
    source_frame_index = 0
    frames_with_detections = 0
    counts: Counter[str] = Counter()
    phase_totals_ms = {name: 0.0 for name in PHASE_NAMES}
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

                class_results: list[Results] = []
                for class_name in class_names:
                    model.set_classes([class_name], embeddings[class_name])
                    result = cast(
                        Results,
                        model.predict(
                            frame,
                            stream=False,
                            device=device,
                            imgsz=args.imgsz,
                            conf=thresholds[class_name],
                            verbose=False,
                        )[0],
                    )
                    class_results.append(result)
                merged = merge_class_results(frame, class_results, class_names)
                for name in PHASE_NAMES:
                    phase_totals_ms[name] += float(merged.speed.get(name, 0.0) or 0.0)
                if merged.boxes is not None and len(merged.boxes):
                    frames_with_detections += 1
                    for class_id in merged.boxes.cls.int().cpu().tolist():
                        counts[class_names[class_id]] += 1

                detection_writer.write(merged.plot(boxes=True, masks=False, labels=True, conf=True))
                segmentation_writer.write(merged.plot(boxes=True, masks=True, labels=True, conf=True))
                frame_count += 1
                if frame_count % 50 == 0:
                    elapsed = time.perf_counter() - start
                    LOGGER.info(
                        "Processed %d frames | overall %.2f FPS | combined inference %.3f ms/frame (%.2f FPS)",
                        frame_count,
                        frame_count / elapsed if elapsed else 0.0,
                        phase_totals_ms["inference"] / frame_count,
                        common.phase_fps(frame_count, phase_totals_ms["inference"]),
                    )
                if args.max_frames and frame_count >= args.max_frames:
                    break
        finally:
            if detection_writer is not None:
                detection_writer.release()
            if segmentation_writer is not None:
                segmentation_writer.release()

    elapsed = time.perf_counter() - start
    model_pipeline_ms = sum(phase_totals_ms.values())
    report = {
        "schema_version": 1,
        "mode": "class_isolated_visual_prompt",
        "bag_directory": str(bag_dir),
        "output_directory": str(output_dir),
        "weights": args.weights,
        "references": [
            {
                "class": reference["class"],
                "image": reference["image"],
                "bbox": reference["bbox"],
                "examples": [
                    {"image": example["image"], "bbox": example["bbox"]}
                    for example in cast(list[dict[str, object]], reference.get("examples") or [reference])
                ],
                "confidence": thresholds[str(reference["class"])],
                "validation_metrics": reference.get("validation_metrics", {}),
            }
            for reference in references
        ],
        "visual_prompt_setup_seconds": setup_seconds,
        "frames": frame_count,
        "start_frame": max(0, int(getattr(args, "start_frame", 0))),
        "frames_with_detections": frames_with_detections,
        "detections_by_class": {name: counts[name] for name in class_names},
        "timing": {
            "overall": {
                "total_seconds": elapsed,
                "average_ms_per_frame": elapsed * 1000 / frame_count if frame_count else 0.0,
                "fps": frame_count / elapsed if elapsed else 0.0,
            },
            **{
                name: {
                    "total_seconds": phase_totals_ms[name] / 1000,
                    "average_ms_per_frame": phase_totals_ms[name] / frame_count if frame_count else 0.0,
                    "fps": common.phase_fps(frame_count, phase_totals_ms[name]),
                }
                for name in PHASE_NAMES
            },
            "model_pipeline": {
                "total_seconds": model_pipeline_ms / 1000,
                "average_ms_per_frame": model_pipeline_ms / frame_count if frame_count else 0.0,
                "fps": common.phase_fps(frame_count, model_pipeline_ms),
            },
        },
        "outputs": {"detection_video": str(detection_path), "segmentation_video": str(segmentation_path)},
    }
    (output_dir / "performance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("Finished %s: %d frames, %.2f overall FPS", bag_dir.name, frame_count, report["timing"]["overall"]["fps"])
    return output_dir


def process_bags(args: argparse.Namespace) -> common.BatchProcessResult:
    bag_dirs = [Path(path).expanduser().resolve() for path in args.bag_dirs]
    if not bag_dirs:
        raise ValueError("At least one rosbag folder is required.")
    device = common.infer_device(args.device)
    _, references = load_reference_selection(args.annotations, args.reference_selection)
    LOGGER.info("Device: %s", device)
    LOGGER.info("Loading YOLOE model once for %d bag(s)", len(bag_dirs))
    model = YOLOE(common.resolve_weight_path(args.weights))
    embeddings, setup_seconds = prepare_visual_embeddings(model, references, device, args.imgsz)
    LOGGER.info("Visual Prompt setup completed in %.3f seconds", setup_seconds)

    output_root = Path(args.output_dir) if args.output_dir is not None else None
    outputs: list[Path] = []
    failures: list[tuple[Path, str]] = []
    for index, raw_bag_dir in enumerate(bag_dirs, start=1):
        try:
            bag_dir = common.ensure_bag_dir(raw_bag_dir)
            output_dir = resolve_output_dir(bag_dir, output_root, index, len(bag_dirs), args.weights)
            outputs.append(
                process_one_bag(args, bag_dir, output_dir, model, references, embeddings, device, setup_seconds)
            )
        except Exception as exc:  # noqa: BLE001
            failures.append((raw_bag_dir, str(exc)))
            LOGGER.error("Bag failed: %s | %s", raw_bag_dir, exc)

    if output_root is not None:
        root = output_root.expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        reports = [json.loads((path / "performance.json").read_text(encoding="utf-8")) for path in outputs]
        summary = {
            "schema_version": 1,
            "mode": "class_isolated_visual_prompt",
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
