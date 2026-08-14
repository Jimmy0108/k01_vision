from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import torch
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
from ultralytics import YOLOE
from ultralytics.engine.results import Results


LOGGER = logging.getLogger("rosbag_yolo26")
DEFAULT_TOPIC = "/image_raw/compressed"
DEFAULT_PROMPTS = ["person", "car", "water dispenser", "traffic cone", "elevator door"]
FLOOR_PROMPT_PROFILE = "floor"
FLOOR_PROMPTS = ["floor", "walkable ground", "corridor floor"]
ELEVATOR_DOOR_DISTRACTORS = (
    "regular door",
    "glass door",
    "metal wall",
    "metal door",
    "stainless steel door",
    "digital lock door",
)
INDOOR_PRECISE_PROMPT_MAP = (
    ("person", "person"),
    ("people", "person"),
    ("pedestrian", "person"),
    ("car", "car"),
    ("water dispenser", "water dispenser"),
    ("drinking water dispenser", "water dispenser"),
    ("water cooler", "water dispenser"),
    ("traffic cone", "traffic cone"),
    ("safety cone", "traffic cone"),
    ("elevator door", "elevator door"),
    ("closed elevator doors", "elevator door"),
    ("elevator entrance", "elevator door"),
    ("lift doors", "elevator door"),
    ("poster", None),
    ("mannequin", None),
    ("refrigerator", None),
    ("cabinet", None),
    ("vending machine", None),
    *((prompt, None) for prompt in ELEVATOR_DOOR_DISTRACTORS),
)
PROMPT_PROFILE_PRESETS = {
    "baseline": {
        "label": "Baseline — Original 5 classes",
        "description": "Original five text prompts without aliases or distractors.",
        "prompt_map": (
            ("person", "person"),
            ("car", "car"),
            ("water dispenser", "water dispenser"),
            ("traffic cone", "traffic cone"),
            ("elevator door", "elevator door"),
        ),
    },
    "indoor_precise": {
        "label": "Indoor precise — Aliases + distractors",
        "description": "Indoor aliases are merged into five classes; common confusers participate but are hidden.",
        "prompt_map": INDOOR_PRECISE_PROMPT_MAP,
    },
    "indoor_complete": {
        "label": "Indoor complete — 6 classes + door distractors",
        "description": (
            "Person, car, water dispenser, traffic cone, elevator door, and floor aliases are merged into six "
            "visible classes; common door confusers participate but are hidden. Recommended confidence: 0.30."
        ),
        "recommended_conf": 0.30,
        "prompt_map": INDOOR_PRECISE_PROMPT_MAP + tuple((prompt, "floor") for prompt in FLOOR_PROMPTS),
    },
    FLOOR_PROMPT_PROFILE: {
        "label": "Floor — Three aliases",
        "description": "Dedicated floor mode; three floor descriptions are merged into one visible floor class.",
        "show_in_text_gui": False,
        "prompt_map": tuple((prompt, "floor") for prompt in FLOOR_PROMPTS),
    },
}
DEFAULT_YOLOE_WEIGHTS = "yoloe-26n-seg.pt"
YOLOE_MODEL_PRESETS = {
    "YOLOE-26n — Fastest": "yoloe-26n-seg.pt",
    "YOLOE-26s — Balanced": "yoloe-26s-seg.pt",
    "YOLOE-26m — Higher accuracy": "yoloe-26m-seg.pt",
    "YOLOE-26l — Large": "yoloe-26l-seg.pt",
    "YOLOE-26x — Largest / slowest": "yoloe-26x-seg.pt",
}
PHASE_NAMES = ("preprocess", "inference", "postprocess")
DEFAULT_FLOOR_CLOSE_KERNEL_PCT = 2.0


@dataclass(frozen=True)
class VideoOutput:
    path: Path
    writer: cv2.VideoWriter


@dataclass(frozen=True)
class BatchProcessResult:
    output_dirs: tuple[Path, ...]
    failures: tuple[tuple[Path, str], ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read a ROS2 Humble rosbag2 folder, run YOLOE zero-shot detection and segmentation, and write two videos.",
    )
    parser.add_argument(
        "bag_dirs",
        type=Path,
        nargs="+",
        help="One or more rosbag2 folders that contain metadata.yaml and .db3 files.",
    )
    parser.add_argument(
        "--topic",
        default=DEFAULT_TOPIC,
        help=f"Compressed image topic to read. Default: {DEFAULT_TOPIC}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Single bag: exact output directory. Multiple bags: output root containing one numbered subfolder per bag. "
            "Default: <each_bag>/<weights_stem>_<prompt_profile>_output"
        ),
    )
    parser.add_argument(
        "--weights",
        default=DEFAULT_YOLOE_WEIGHTS,
        help="YOLOE text/visual-prompt segmentation weights filename or path.",
    )
    parser.add_argument("--device", default=None, help="Inference device, for example cuda:0 or cpu. Default: auto-detect.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument(
        "--min-box-area-pct",
        type=float,
        default=0.0,
        help="Remove detections whose box area is smaller than this percentage of the image. 0 disables filtering.",
    )
    parser.add_argument("--fps", type=float, default=30.0, help="FPS for the output videos.")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional limit for quick smoke tests. 0 means no limit.")
    parser.add_argument(
        "--prompts",
        "--classes",
        dest="prompts",
        nargs="*",
        default=DEFAULT_PROMPTS,
        help="Text prompts used as the YOLOE zero-shot vocabulary.",
    )
    parser.add_argument(
        "--prompt-profile",
        choices=tuple(PROMPT_PROFILE_PRESETS),
        default=None,
        help="Optional built-in prompt profile. When set, it overrides --prompts and applies alias/hidden-class mapping.",
    )
    parser.add_argument("--half", action="store_true", help="Force half precision on CUDA.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    return parser.parse_args()


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s %(message)s")


def ensure_bag_dir(bag_dir: Path) -> Path:
    bag_dir = bag_dir.expanduser().resolve()
    metadata = bag_dir / "metadata.yaml"
    if not bag_dir.exists():
        raise FileNotFoundError(f"Bag directory does not exist: {bag_dir}")
    if not metadata.exists():
        raise FileNotFoundError(f"metadata.yaml not found in bag directory: {metadata}")
    return bag_dir


def resolve_output_dir(bag_dir: Path, output_dir: Path | None) -> Path:
    resolved = output_dir if output_dir is not None else bag_dir / "yoloe_output"
    resolved = resolved.expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def model_output_dir_name(weights: str, prompt_profile: str | None = None) -> str:
    stem = Path(weights).stem.strip() or "yoloe_custom"
    profile_suffix = f"_{prompt_profile}" if prompt_profile else "_custom"
    return f"{stem}{profile_suffix}_output"


def resolve_job_output_dir(
    bag_dir: Path,
    output_root: Path | None,
    job_index: int,
    job_count: int,
    weights: str,
    prompt_profile: str | None = None,
) -> Path:
    output_name = model_output_dir_name(weights, prompt_profile)
    if output_root is None:
        resolved = bag_dir / output_name
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved
    if job_count == 1:
        return resolve_output_dir(bag_dir, output_root)
    job_dir = output_root.expanduser().resolve() / f"{job_index:03d}_{bag_dir.name}_{output_name}"
    job_dir.mkdir(parents=True, exist_ok=True)
    return job_dir


def resolve_weight_path(weight: str) -> str:
    candidate = Path(weight)
    if candidate.is_file():
        return str(candidate.resolve())

    local_candidate = Path(__file__).resolve().parent / weight
    if local_candidate.is_file():
        return str(local_candidate.resolve())

    return weight


def open_video_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    fourcc = getattr(cv2, "VideoWriter_fourcc")(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    return writer


def decode_compressed_image(raw_msg: object) -> np.ndarray:
    data = getattr(raw_msg, "data", None)
    if data is None:
        raise ValueError("CompressedImage message does not contain data")
    buffer = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Failed to decode compressed image frame")
    return frame


def normalize_prompts(class_names: list[str]) -> list[str]:
    prompts = [name.strip() for name in class_names if name.strip()]
    if not prompts:
        raise ValueError("At least one YOLOE text prompt is required.")
    return list(dict.fromkeys(prompts))


def resolve_prompt_configuration(
    profile_key: str | None,
    custom_prompts: list[str],
) -> tuple[list[str], dict[str, str | None], list[str]]:
    """Resolve inference prompts, output mappings, and visible canonical classes."""
    if profile_key:
        if profile_key not in PROMPT_PROFILE_PRESETS:
            raise ValueError(f"Unknown prompt profile: {profile_key}")
        prompt_map_items = PROMPT_PROFILE_PRESETS[profile_key]["prompt_map"]
        prompts = [str(prompt) for prompt, _ in prompt_map_items]
        output_map = {str(prompt): canonical for prompt, canonical in prompt_map_items}
    else:
        prompts = normalize_prompts(custom_prompts)
        output_map = {prompt: prompt for prompt in prompts}

    output_classes = list(dict.fromkeys(name for name in output_map.values() if name is not None))
    if not output_classes:
        raise ValueError("Prompt configuration must contain at least one visible output class.")
    return prompts, output_map, output_classes


def filter_and_canonicalize_result(
    result: Results,
    prompts: list[str],
    output_map: dict[str, str | None],
    output_classes: list[str],
) -> Results:
    """Hide distractor detections and remap prompt aliases to stable output class names."""
    if result.boxes is None:
        result.names = dict(enumerate(output_classes))
        return result

    canonical_ids = {name: index for index, name in enumerate(output_classes)}
    keep_indices: list[int] = []
    remapped_ids: list[int] = []
    for index, class_id in enumerate(result.boxes.cls.int().cpu().tolist()):
        prompt = prompts[class_id]
        canonical_name = output_map.get(prompt)
        if canonical_name is None:
            continue
        keep_indices.append(index)
        remapped_ids.append(canonical_ids[canonical_name])

    filtered = result[keep_indices]
    filtered.names = dict(enumerate(output_classes))
    if filtered.boxes is not None and remapped_ids:
        filtered.boxes.data[:, -1] = filtered.boxes.data.new_tensor(remapped_ids)
    return filtered


def filter_small_boxes(result: Results, frame_shape: tuple[int, ...], min_box_area_pct: float) -> Results:
    """Remove detections with boxes smaller than a percentage of the full image."""
    if result.boxes is None or not len(result.boxes) or min_box_area_pct <= 0:
        return result
    frame_area = float(frame_shape[0] * frame_shape[1])
    minimum_area = frame_area * min_box_area_pct / 100.0
    xyxy = result.boxes.xyxy
    areas = (xyxy[:, 2] - xyxy[:, 0]).clamp(min=0) * (xyxy[:, 3] - xyxy[:, 1]).clamp(min=0)
    keep_indices = (areas >= minimum_area).nonzero(as_tuple=False).flatten().cpu().tolist()
    filtered = result[keep_indices]
    filtered.names = result.names
    return filtered


def merge_and_close_floor_masks(
    result: Results,
    floor_class_name: str = "floor",
    close_kernel_pct: float = DEFAULT_FLOOR_CLOSE_KERNEL_PCT,
) -> Results:
    """Merge every floor instance into one mask and close small gaps caused by lighting."""
    if result.boxes is None or not len(result.boxes) or result.masks is None:
        return result
    if len(result.masks.data) != len(result.boxes):
        return result

    floor_class_ids = {class_id for class_id, name in result.names.items() if name == floor_class_name}
    floor_indices = [
        index
        for index, class_id in enumerate(result.boxes.cls.int().cpu().tolist())
        if class_id in floor_class_ids
    ]
    if not floor_indices:
        return result

    masks = result.masks.data
    union_mask = masks[floor_indices].amax(dim=0)
    if close_kernel_pct > 0:
        mask_height, mask_width = union_mask.shape[-2:]
        kernel_size = max(3, int(round(min(mask_height, mask_width) * close_kernel_pct / 100.0)))
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        closed = cv2.morphologyEx(
            (union_mask.detach().cpu().numpy() > 0.5).astype(np.uint8),
            cv2.MORPH_CLOSE,
            kernel,
        )
        union_mask = torch.as_tensor(closed, device=masks.device, dtype=masks.dtype)

    non_floor_indices = [index for index in range(len(result.boxes)) if index not in set(floor_indices)]
    representative = result.boxes.data[floor_indices[0]].clone()
    representative[-2] = result.boxes.conf[floor_indices].max()
    representative[-1] = next(iter(floor_class_ids))

    nonzero = torch.nonzero(union_mask > 0.5, as_tuple=False)
    if len(nonzero):
        mask_height, mask_width = union_mask.shape[-2:]
        frame_height, frame_width = result.orig_shape
        y1, x1 = nonzero.amin(dim=0)
        y2, x2 = nonzero.amax(dim=0) + 1
        representative[0] = x1.to(representative.dtype) * frame_width / mask_width
        representative[1] = y1.to(representative.dtype) * frame_height / mask_height
        representative[2] = x2.to(representative.dtype) * frame_width / mask_width
        representative[3] = y2.to(representative.dtype) * frame_height / mask_height

    box_indices = torch.as_tensor(non_floor_indices, device=result.boxes.data.device, dtype=torch.long)
    mask_indices = torch.as_tensor(non_floor_indices, device=masks.device, dtype=torch.long)
    new_boxes = torch.cat((result.boxes.data[box_indices], representative.unsqueeze(0)), dim=0)
    new_masks = torch.cat((masks[mask_indices], union_mask.unsqueeze(0)), dim=0)
    return Results(
        orig_img=result.orig_img,
        path=result.path,
        names=result.names,
        boxes=new_boxes,
        masks=new_masks,
        speed=dict(result.speed),
    )


def infer_device(explicit_device: str | None) -> str:
    if explicit_device:
        normalized = explicit_device.strip().lower()
        if normalized in {"gpu", "cuda"}:
            return "cuda:0"
        if normalized.startswith("cuda:") or normalized.startswith("cpu"):
            return normalized
        if normalized == "auto":
            explicit_device = None
        else:
            return explicit_device
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def normalize_device_text(device_text: str | None) -> str | None:
    if device_text is None:
        return None
    normalized = device_text.strip().lower()
    if not normalized or normalized == "auto":
        return None
    if normalized in {"gpu", "cuda"}:
        return "cuda:0"
    if normalized.startswith("cuda:") or normalized.startswith("cpu"):
        return normalized
    return device_text


def make_connection_list(reader: AnyReader, topic: str):
    matches = [connection for connection in reader.connections if connection.topic == topic]
    if not matches:
        available_topics = sorted({connection.topic for connection in reader.connections})
        raise ValueError(f"Topic not found: {topic}. Available topics: {available_topics}")
    return matches


def phase_fps(frame_count: int, total_ms: float) -> float:
    return (frame_count * 1000.0 / total_ms) if total_ms > 0 else 0.0


def _process_one_bag(
    args: argparse.Namespace,
    bag_dir: Path,
    output_dir: Path,
    model: YOLOE,
    predict_kwargs: dict[str, object],
    prompts: list[str],
    output_map: dict[str, str | None],
    output_classes: list[str],
    prompt_profile: str | None,
) -> Path:
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    LOGGER.info("Bag directory: %s", bag_dir)
    LOGGER.info("Output directory: %s", output_dir)

    detection_video_path = output_dir / "detection.mp4"
    segmentation_video_path = output_dir / "segmentation.mp4"

    frame_count = 0
    frames_with_detections = 0
    detection_counts: Counter[str] = Counter()
    raw_detection_counts: Counter[str] = Counter()
    phase_totals_ms = {name: 0.0 for name in PHASE_NAMES}
    start_time = time.perf_counter()
    with AnyReader([bag_dir], default_typestore=typestore) as reader:
        connections = make_connection_list(reader, args.topic)
        detection_writer: cv2.VideoWriter | None = None
        segmentation_writer: cv2.VideoWriter | None = None

        try:
            for connection, timestamp, rawdata in reader.messages(connections=connections):
                msg = reader.deserialize(rawdata, connection.msgtype)
                frame = decode_compressed_image(msg)

                if detection_writer is None or segmentation_writer is None:
                    height, width = frame.shape[:2]
                    detection_writer = open_video_writer(detection_video_path, args.fps, width, height)
                    segmentation_writer = open_video_writer(segmentation_video_path, args.fps, width, height)

                results = list(model.predict(frame, stream=False, **predict_kwargs))
                result = cast(Results, results[0])
                latest_phase_ms = {name: float(result.speed.get(name, 0.0) or 0.0) for name in PHASE_NAMES}
                for name, milliseconds in latest_phase_ms.items():
                    phase_totals_ms[name] += milliseconds
                if result.boxes is not None:
                    for class_id in result.boxes.cls.int().cpu().tolist():
                        raw_detection_counts[prompts[class_id]] += 1
                result = filter_and_canonicalize_result(result, prompts, output_map, output_classes)
                result = filter_small_boxes(
                    result,
                    frame.shape,
                    max(0.0, float(getattr(args, "min_box_area_pct", 0.0))),
                )
                if "floor" in output_classes:
                    result = merge_and_close_floor_masks(result)
                if result.boxes is not None and len(result.boxes):
                    frames_with_detections += 1
                    for class_id in result.boxes.cls.int().cpu().tolist():
                        detection_counts[output_classes[class_id]] += 1
                det_frame = result.plot(boxes=True, masks=False, labels=True, conf=True)
                seg_frame = result.plot(boxes=True, masks=True, labels=True, conf=True)

                detection_writer.write(det_frame)
                segmentation_writer.write(seg_frame)

                frame_count += 1
                if frame_count % 50 == 0:
                    running_elapsed = time.perf_counter() - start_time
                    running_overall_fps = frame_count / running_elapsed if running_elapsed > 0 else 0.0
                    LOGGER.info(
                        "Processed %d frames | overall %.2f FPS | preprocess %.3f ms/frame (%.2f FPS) | "
                        "inference %.3f ms/frame (%.2f FPS) | postprocess %.3f ms/frame (%.2f FPS)",
                        frame_count,
                        running_overall_fps,
                        phase_totals_ms["preprocess"] / frame_count,
                        phase_fps(frame_count, phase_totals_ms["preprocess"]),
                        phase_totals_ms["inference"] / frame_count,
                        phase_fps(frame_count, phase_totals_ms["inference"]),
                        phase_totals_ms["postprocess"] / frame_count,
                        phase_fps(frame_count, phase_totals_ms["postprocess"]),
                    )
                if args.max_frames and frame_count >= args.max_frames:
                    LOGGER.info("Stopped after %d frames due to --max-frames", frame_count)
                    break
        finally:
            if detection_writer is not None:
                detection_writer.release()
            if segmentation_writer is not None:
                segmentation_writer.release()

    elapsed_seconds = time.perf_counter() - start_time
    average_fps = (frame_count / elapsed_seconds) if elapsed_seconds > 0 else 0.0

    LOGGER.info("Done. Wrote %d frames", frame_count)
    LOGGER.info("Total time: %.2f seconds", elapsed_seconds)
    LOGGER.info("Overall pipeline FPS: %.2f", average_fps)
    for name in PHASE_NAMES:
        total_ms = phase_totals_ms[name]
        average_ms = total_ms / frame_count if frame_count else 0.0
        LOGGER.info(
            "%s: total %.3f seconds | average %.3f ms/frame | FPS %.2f",
            name.capitalize(),
            total_ms / 1000.0,
            average_ms,
            phase_fps(frame_count, total_ms),
        )
    model_pipeline_ms = sum(phase_totals_ms.values())
    LOGGER.info(
        "Model pipeline (preprocess + inference + postprocess): total %.3f seconds | average %.3f ms/frame | FPS %.2f",
        model_pipeline_ms / 1000.0,
        model_pipeline_ms / frame_count if frame_count else 0.0,
        phase_fps(frame_count, model_pipeline_ms),
    )
    LOGGER.info("Frames with detections: %d/%d", frames_with_detections, frame_count)
    LOGGER.info(
        "Visible detections by class (per-frame instances): %s",
        ", ".join(f"{name}={detection_counts[name]}" for name in output_classes),
    )
    LOGGER.info("Detection video: %s", detection_video_path)
    LOGGER.info("Segmentation video: %s", segmentation_video_path)
    performance = {
        "schema_version": 1,
        "bag_directory": str(bag_dir),
        "output_directory": str(output_dir),
        "prompt_profile": prompt_profile or "custom",
        "prompts": prompts,
        "output_classes": output_classes,
        "prompt_output_map": output_map,
        "minimum_box_area": {
            "percent_of_image": max(0.0, float(getattr(args, "min_box_area_pct", 0.0))),
            "fraction_of_image": max(0.0, float(getattr(args, "min_box_area_pct", 0.0))) / 100.0,
        },
        "frames": frame_count,
        "frames_with_detections": frames_with_detections,
        "detections_by_prompt": {name: detection_counts[name] for name in output_classes},
        "raw_detections_by_prompt": {prompt: raw_detection_counts[prompt] for prompt in prompts},
        "timing": {
            "overall": {
                "total_seconds": elapsed_seconds,
                "average_ms_per_frame": elapsed_seconds * 1000.0 / frame_count if frame_count else 0.0,
                "fps": average_fps,
            },
            **{
                name: {
                    "total_seconds": phase_totals_ms[name] / 1000.0,
                    "average_ms_per_frame": phase_totals_ms[name] / frame_count if frame_count else 0.0,
                    "fps": phase_fps(frame_count, phase_totals_ms[name]),
                }
                for name in PHASE_NAMES
            },
            "model_pipeline": {
                "total_seconds": model_pipeline_ms / 1000.0,
                "average_ms_per_frame": model_pipeline_ms / frame_count if frame_count else 0.0,
                "fps": phase_fps(frame_count, model_pipeline_ms),
            },
        },
        "outputs": {
            "detection_video": str(detection_video_path),
            "segmentation_video": str(segmentation_video_path),
        },
    }
    performance_path = output_dir / "performance.json"
    performance_path.write_text(json.dumps(performance, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("Performance report: %s", performance_path)
    return output_dir


def process_bags(args: argparse.Namespace) -> BatchProcessResult:
    raw_bag_dirs = getattr(args, "bag_dirs", None)
    if raw_bag_dirs is None:
        raw_bag_dirs = [getattr(args, "bag_dir")]
    bag_dirs = [Path(path).expanduser().resolve() for path in raw_bag_dirs]
    if not bag_dirs:
        raise ValueError("At least one rosbag folder is required.")

    device = infer_device(args.device)
    use_half = bool(args.half and device.startswith("cuda"))
    if args.half and not device.startswith("cuda"):
        LOGGER.warning("Half precision was requested but the selected device is not CUDA; running in full precision.")

    prompt_profile = getattr(args, "prompt_profile", None)
    prompts, output_map, output_classes = resolve_prompt_configuration(prompt_profile, args.prompts)
    LOGGER.info("Batch contains %d rosbag folder(s)", len(bag_dirs))
    LOGGER.info("Device: %s", device)
    LOGGER.info("YOLOE text prompts: %s", ", ".join(prompts))
    LOGGER.info("Prompt profile: %s", prompt_profile or "custom")
    LOGGER.info("Visible output classes: %s", ", ".join(output_classes))
    LOGGER.info("Loading YOLOE model once for the entire batch")
    model = YOLOE(resolve_weight_path(args.weights))
    model.set_classes(prompts)
    predict_kwargs: dict[str, object] = {
        "device": device,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "verbose": False,
    }
    if use_half:
        predict_kwargs["half"] = True

    output_root = Path(args.output_dir) if args.output_dir is not None else None
    outputs: list[Path] = []
    failures: list[tuple[Path, str]] = []
    for job_index, raw_bag_dir in enumerate(bag_dirs, start=1):
        LOGGER.info("========== Batch job %d/%d: %s ==========", job_index, len(bag_dirs), raw_bag_dir.name)
        try:
            bag_dir = ensure_bag_dir(raw_bag_dir)
            output_dir = resolve_job_output_dir(
                bag_dir,
                output_root,
                job_index,
                len(bag_dirs),
                args.weights,
                prompt_profile,
            )
            outputs.append(
                _process_one_bag(
                    args,
                    bag_dir,
                    output_dir,
                    model,
                    predict_kwargs,
                    prompts,
                    output_map,
                    output_classes,
                    prompt_profile,
                )
            )
        except Exception as exc:  # noqa: BLE001
            failures.append((raw_bag_dir, str(exc)))
            LOGGER.error("Batch job %d/%d failed: %s", job_index, len(bag_dirs), exc)

    LOGGER.info("========== Batch summary: %d succeeded, %d failed ==========" , len(outputs), len(failures))
    for failed_bag, message in failures:
        LOGGER.error("Failed bag: %s | %s", failed_bag, message)
    if output_root is not None:
        resolved_output_root = output_root.expanduser().resolve()
        resolved_output_root.mkdir(parents=True, exist_ok=True)
        reports = [json.loads((output / "performance.json").read_text(encoding="utf-8")) for output in outputs]
        batch_summary = {
            "schema_version": 1,
            "requested_bags": len(bag_dirs),
            "succeeded": len(outputs),
            "failed": len(failures),
            "failures": [{"bag_directory": str(path), "error": message} for path, message in failures],
            "results": reports,
        }
        batch_summary_path = resolved_output_root / "batch_summary.json"
        batch_summary_path.write_text(json.dumps(batch_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        LOGGER.info("Batch performance summary: %s", batch_summary_path)
    return BatchProcessResult(tuple(outputs), tuple(failures))


def process_bag(args: argparse.Namespace) -> None:
    """Backward-compatible single/batch entry point used by older callers."""
    result = process_bags(args)
    if not result.output_dirs:
        raise RuntimeError("No rosbag job completed successfully.")


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)
    result = process_bags(args)
    if result.failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
