from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from visual_prompt_annotator_gui import ANNOTATION_FILENAME, VisualPromptAnnotator


class VisualPromptAnnotatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_load_box_save_and_reload_without_modifying_photo(self) -> None:
        source = Path(__file__).resolve().parent / "reference_photos" / "IMG_9751.JPG"
        self.assertTrue(source.is_file())

        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            copied = folder / source.name
            shutil.copy2(source, copied)
            original_hash = hashlib.sha256(copied.read_bytes()).hexdigest()

            window = VisualPromptAnnotator(auto_load_default=False)
            window.load_folder(folder)
            self.assertEqual(len(window.image_paths), 1)
            self.assertFalse(window.canvas.image.isNull())
            window.class_combo.setCurrentText("water dispenser")
            window.add_box([100, 200, 900, 1800])
            window.save_annotations(silent=True)
            window.close()

            payload = json.loads((folder / ANNOTATION_FILENAME).read_text(encoding="utf-8"))
            objects = payload["images"][source.name]["objects"]
            self.assertEqual(objects, [{"class": "water dispenser", "bbox": [100, 200, 900, 1800]}])
            self.assertEqual(hashlib.sha256(copied.read_bytes()).hexdigest(), original_hash)

            reloaded = VisualPromptAnnotator(auto_load_default=False)
            reloaded.load_folder(folder)
            self.assertEqual(reloaded.current_objects(), objects)
            reloaded.close()


if __name__ == "__main__":
    unittest.main()
