from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import torch
from PySide6.QtWidgets import QApplication
from ultralytics.engine.results import Results

import process_rosbag_yoloe_hybrid as hybrid
import process_rosbag_yolo26 as text_pipeline
from rosbag_yolo26_gui import MainWindow


def make_result(frame: np.ndarray, names: list[str], boxes: list[list[float]]) -> Results:
    box_tensor = torch.tensor(boxes, dtype=torch.float32) if boxes else None
    mask_tensor = torch.ones((len(boxes), frame.shape[0], frame.shape[1]), dtype=torch.float32) if boxes else None
    return Results(frame, path="synthetic.jpg", names=dict(enumerate(names)), boxes=box_tensor, masks=mask_tensor)


class HybridPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_merge_maps_all_five_classes_and_filters_same_class_duplicate(self) -> None:
        frame = np.zeros((120, 200, 3), dtype=np.uint8)
        text = make_result(
            frame,
            hybrid.TEXT_CLASSES,
            [
                [5, 5, 45, 90, 0.90, 0],
                [6, 6, 44, 89, 0.60, 0],
                [50, 10, 100, 80, 0.85, 1],
                [105, 20, 125, 75, 0.80, 2],
                [160, 5, 195, 100, 0.65, hybrid.TEXT_CLASSES.index("elevator number display")],
            ],
        )
        visual = {
            "water dispenser": make_result(frame, ["water dispenser"], [[130, 10, 155, 90, 0.75, 0]]),
            "elevator door": make_result(frame, ["elevator door"], [[160, 5, 195, 100, 0.70, 0]]),
        }

        merged = hybrid.merge_hybrid_results(frame, text, visual, 0.70, 0.90)

        self.assertEqual(len(merged.boxes), 5)
        class_names = {merged.names[class_id] for class_id in merged.boxes.cls.int().tolist()}
        self.assertEqual(class_names, set(hybrid.OUTPUT_CLASSES))
        self.assertIsNotNone(merged.masks)
        self.assertEqual(len(merged.masks.data), 5)

    def test_hybrid_floor_configuration_merges_floor_aliases_into_six_classes(self) -> None:
        text_classes, text_output_classes, output_classes = hybrid.resolve_hybrid_configuration(True)
        self.assertEqual(text_classes, hybrid.HYBRID_FLOOR_TEXT_CLASSES)
        self.assertEqual(
            output_classes,
            ["person", "car", "water dispenser", "traffic cone", "elevator entrance", "floor"],
        )
        self.assertEqual(
            [text_output_classes[text_classes.index(prompt)] for prompt in text_pipeline.FLOOR_PROMPTS],
            ["floor", "floor", "floor"],
        )

        frame = np.zeros((120, 200, 3), dtype=np.uint8)
        text = make_result(
            frame,
            text_classes,
            [
                [5, 5, 45, 90, 0.90, text_classes.index("person")],
                [0, 75, 200, 120, 0.80, text_classes.index("corridor floor")],
                [160, 5, 195, 100, 0.65, text_classes.index("elevator number display")],
            ],
        )
        visual = {
            "water dispenser": make_result(frame, ["water dispenser"], [[130, 10, 155, 90, 0.75, 0]]),
            "elevator door": make_result(frame, ["elevator door"], [[160, 5, 195, 100, 0.70, 0]]),
        }

        merged = hybrid.merge_hybrid_results(
            frame,
            text,
            visual,
            0.70,
            0.90,
            text_output_classes,
            output_classes,
        )

        class_names = {merged.names[class_id] for class_id in merged.boxes.cls.int().tolist()}
        self.assertEqual(class_names, {"person", "water dispenser", "elevator entrance", "floor"})

    def test_cross_class_near_identical_boxes_keep_higher_confidence(self) -> None:
        boxes = torch.tensor(
            [[10, 10, 80, 90, 0.85, 2], [10, 10, 80, 90, 0.40, 4]],
            dtype=torch.float32,
        )
        self.assertEqual(hybrid.overlap_filter_indices(boxes, 0.70, 0.90), [0])

    def test_small_box_filter_uses_percentage_of_image_area(self) -> None:
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        result = make_result(
            frame,
            ["person"],
            [
                [0, 0, 5, 5, 0.90, 0],
                [20, 20, 40, 40, 0.80, 0],
            ],
        )
        result.speed = {"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0}

        filtered = hybrid.filter_small_boxes(result, frame.shape, 0.20)

        self.assertEqual(len(filtered.boxes), 1)
        self.assertEqual(filtered.boxes.xyxy.int().tolist(), [[20, 20, 40, 40]])
        self.assertEqual(filtered.speed, result.speed)

    def test_floor_instances_are_merged_and_small_gap_is_closed(self) -> None:
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = make_result(
            frame,
            ["person", "floor"],
            [
                [5, 5, 15, 30, 0.90, 0],
                [10, 50, 48, 90, 0.70, 1],
                [52, 50, 90, 90, 0.80, 1],
            ],
        )
        result.masks.data.zero_()
        result.masks.data[0, 5:30, 5:15] = 1
        result.masks.data[1, 50:90, 10:48] = 1
        result.masks.data[2, 50:90, 52:90] = 1

        merged = text_pipeline.merge_and_close_floor_masks(result, close_kernel_pct=7.0)

        self.assertEqual(merged.names, result.names)
        self.assertEqual(len(merged.boxes), 2)
        self.assertEqual(merged.boxes.cls.int().tolist(), [0, 1])
        self.assertEqual(merged.masks.data[1, 60, 50].item(), 1)
        self.assertEqual(merged.boxes.xyxy[1].int().tolist(), [10, 50, 90, 90])

    def test_text_prompts_use_per_class_confidence(self) -> None:
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        result = make_result(
            frame,
            hybrid.TEXT_CLASSES,
            [
                [0, 0, 20, 20, 0.20, 0],
                [20, 0, 40, 20, 0.16, hybrid.TEXT_CLASSES.index("elevator number display")],
                [40, 0, 60, 20, 0.14, hybrid.TEXT_CLASSES.index("elevator number display")],
            ],
        )
        result.speed = {"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0}

        filtered = hybrid.filter_class_confidence(
            result,
            {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.15, 4: 0.15},
        )

        self.assertEqual(len(filtered.boxes), 1)
        self.assertEqual(filtered.boxes.cls.int().tolist(), [3])
        self.assertEqual(filtered.speed, result.speed)

    def test_visual_elevator_requires_same_frame_hidden_context_confirmation(self) -> None:
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        visual = make_result(frame, ["elevator door"], [[100, 10, 180, 90, 0.30, 0]])
        unrelated_text = make_result(
            frame,
            hybrid.HYBRID_FLOOR_TEXT_CLASSES,
            [[0, 0, 40, 80, 0.50, hybrid.HYBRID_FLOOR_TEXT_CLASSES.index("person")]],
        )
        confirmed_text = make_result(
            frame,
            hybrid.HYBRID_FLOOR_TEXT_CLASSES,
            [[0, 0, 20, 20, 0.20, hybrid.HYBRID_FLOOR_TEXT_CLASSES.index("elevator number display")]],
        )

        rejected = hybrid.gate_visual_result_with_text(
            visual,
            unrelated_text,
            [hybrid.HYBRID_FLOOR_TEXT_CLASSES.index(prompt) for prompt in hybrid.ELEVATOR_CONTEXT_PROMPTS],
            0.0,
        )
        confirmed = hybrid.gate_visual_result_with_text(
            visual,
            confirmed_text,
            [hybrid.HYBRID_FLOOR_TEXT_CLASSES.index(prompt) for prompt in hybrid.ELEVATOR_CONTEXT_PROMPTS],
            0.0,
        )

        self.assertEqual(len(rejected.boxes), 0)
        self.assertEqual(len(confirmed.boxes), 1)

    def test_gui_hybrid_mode_uses_balanced_model_and_fixed_text_classes(self) -> None:
        window = MainWindow()
        try:
            window.mode_combo.setCurrentIndex(window.mode_combo.findData("hybrid"))
            config = window.build_run_config()
            self.assertEqual(config.mode, "hybrid")
            self.assertEqual(config.weights, "yoloe-26s-seg.pt")
            self.assertEqual(config.prompts, hybrid.TEXT_CLASSES)
            self.assertEqual(config.visual_interval, 5)
            self.assertAlmostEqual(config.min_box_area_pct, 0.20)
            self.assertFalse(config.half)
            self.assertFalse(window.prompt_profile_combo.isEnabled())
            self.assertEqual(window.selected_output_name(), "yoloe-26s-seg_hybrid_output")
        finally:
            window.close()

    def test_gui_hybrid_floor_mode_uses_visual_references_and_six_class_output(self) -> None:
        window = MainWindow()
        try:
            window.mode_combo.setCurrentIndex(window.mode_combo.findData("hybrid_floor"))
            config = window.build_run_config()
            self.assertEqual(config.mode, "hybrid_floor")
            self.assertEqual(config.weights, "yoloe-26s-seg.pt")
            self.assertEqual(config.prompts, hybrid.HYBRID_FLOOR_TEXT_CLASSES)
            self.assertTrue(window.annotations_edit.isEnabled())
            self.assertTrue(window.reference_selection_edit.isEnabled())
            self.assertFalse(window.prompt_profile_combo.isEnabled())
            self.assertEqual(window.selected_output_name(), "yoloe-26s-seg_hybrid_floor_output")
        finally:
            window.close()

    def test_gui_floor_mode_uses_three_fixed_aliases_and_separate_output(self) -> None:
        window = MainWindow()
        try:
            window.mode_combo.setCurrentIndex(window.mode_combo.findData("floor"))
            config = window.build_run_config()
            self.assertEqual(config.mode, "floor")
            self.assertEqual(config.weights, "yoloe-26s-seg.pt")
            self.assertEqual(config.prompts, text_pipeline.FLOOR_PROMPTS)
            self.assertEqual(config.prompt_profile, text_pipeline.FLOOR_PROMPT_PROFILE)
            self.assertFalse(window.prompt_profile_combo.isEnabled())
            self.assertFalse(window.annotations_edit.isEnabled())
            self.assertEqual(window.selected_output_name(), "yoloe-26s-seg_floor_output")

            prompts, output_map, output_classes = text_pipeline.resolve_prompt_configuration(
                config.prompt_profile,
                config.prompts,
            )
            self.assertEqual(prompts, text_pipeline.FLOOR_PROMPTS)
            self.assertEqual(output_classes, ["floor"])
            self.assertTrue(all(output_map[prompt] == "floor" for prompt in prompts))
        finally:
            window.close()

    def test_gui_input_settings_are_vertically_scrollable(self) -> None:
        window = MainWindow()
        try:
            window.resize(1000, 650)
            window.show()
            self.app.processEvents()
            scroll_bar = window.input_scroll_area.verticalScrollBar()
            self.assertTrue(scroll_bar.isVisible())
            self.assertGreater(scroll_bar.maximum(), 0)
            scroll_bar.setValue(scroll_bar.maximum())
            self.app.processEvents()
            self.assertEqual(scroll_bar.value(), scroll_bar.maximum())
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
