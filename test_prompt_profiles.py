from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import torch
from PySide6.QtWidgets import QApplication
from ultralytics.engine.results import Results

import process_rosbag_yolo26 as pipeline
from rosbag_yolo26_gui import MainWindow


class PromptProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_indoor_profile_aliases_and_hidden_distractors(self) -> None:
        prompts, output_map, output_classes = pipeline.resolve_prompt_configuration("indoor_precise", [])
        water_cooler_id = prompts.index("water cooler")
        cabinet_id = prompts.index("cabinet")
        elevator_id = prompts.index("closed elevator doors")
        boxes = torch.tensor(
            [
                [10, 10, 50, 80, 0.90, water_cooler_id],
                [60, 10, 100, 80, 0.85, cabinet_id],
                [110, 10, 160, 90, 0.80, elevator_id],
            ],
            dtype=torch.float32,
        )
        result = Results(
            np.zeros((100, 200, 3), dtype=np.uint8),
            path="synthetic.jpg",
            names=dict(enumerate(prompts)),
            boxes=boxes,
        )

        filtered = pipeline.filter_and_canonicalize_result(result, prompts, output_map, output_classes)

        self.assertEqual(len(filtered.boxes), 2)
        names = [filtered.names[class_id] for class_id in filtered.boxes.cls.int().tolist()]
        self.assertEqual(names, ["water dispenser", "elevator door"])

    def test_indoor_complete_outputs_six_classes_and_hides_metal_doors(self) -> None:
        prompts, output_map, output_classes = pipeline.resolve_prompt_configuration("indoor_complete", [])

        self.assertEqual(
            output_classes,
            ["person", "car", "water dispenser", "traffic cone", "elevator door", "floor"],
        )
        self.assertEqual(output_map["corridor floor"], "floor")
        self.assertEqual(output_map["people"], "person")
        self.assertIsNone(output_map["metal door"])
        self.assertIsNone(output_map["stainless steel door"])
        self.assertIsNone(output_map["digital lock door"])

        boxes = torch.tensor(
            [
                [10, 10, 80, 90, 0.90, prompts.index("walkable ground")],
                [90, 10, 160, 90, 0.85, prompts.index("metal door")],
            ],
            dtype=torch.float32,
        )
        result = Results(
            np.zeros((100, 200, 3), dtype=np.uint8),
            path="synthetic.jpg",
            names=dict(enumerate(prompts)),
            boxes=boxes,
        )

        filtered = pipeline.filter_and_canonicalize_result(result, prompts, output_map, output_classes)

        self.assertEqual(len(filtered.boxes), 1)
        self.assertEqual(filtered.names[int(filtered.boxes.cls[0])], "floor")

    def test_small_box_filter_is_available_to_text_pipeline(self) -> None:
        result = Results(
            np.zeros((100, 200, 3), dtype=np.uint8),
            path="synthetic.jpg",
            names={0: "person"},
            boxes=torch.tensor(
                [
                    [0, 0, 5, 5, 0.90, 0],
                    [0, 0, 100, 50, 0.85, 0],
                ],
                dtype=torch.float32,
            ),
        )

        filtered = pipeline.filter_small_boxes(result, result.orig_img.shape, 1.0)

        self.assertEqual(len(filtered.boxes), 1)
        self.assertEqual(filtered.boxes.xyxy[0].tolist(), [0.0, 0.0, 100.0, 50.0])

    def test_gui_profile_switch_and_output_names(self) -> None:
        window = MainWindow()
        try:
            indoor_index = window.prompt_profile_combo.findData("indoor_precise")
            window.prompt_profile_combo.setCurrentIndex(indoor_index)
            self.assertTrue(window.prompts_edit.isReadOnly())
            self.assertIn("water cooler", window.prompts_edit.text())
            self.assertEqual(window.build_run_config().prompt_profile, "indoor_precise")
            self.assertEqual(
                pipeline.model_output_dir_name("yoloe-26s-seg.pt", "indoor_precise"),
                "yoloe-26s-seg_indoor_precise_output",
            )

            complete_index = window.prompt_profile_combo.findData("indoor_complete")
            window.prompt_profile_combo.setCurrentIndex(complete_index)
            config = window.build_run_config()
            self.assertEqual(config.prompt_profile, "indoor_complete")
            self.assertAlmostEqual(config.conf, 0.30)
            self.assertIn("corridor floor", window.prompts_edit.text())
            self.assertTrue(window.min_box_area_spin.isEnabled())

            custom_index = window.prompt_profile_combo.findData(None)
            window.prompt_profile_combo.setCurrentIndex(custom_index)
            self.assertFalse(window.prompts_edit.isReadOnly())
            self.assertIsNone(window.build_run_config().prompt_profile)
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
