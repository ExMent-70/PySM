"""Проверка кластеризации оригиналов без реальных моделей и фотосессий."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent))

from _lib.application.pipeline import run_pipeline
from _lib.config.config import ConfigManager
from _lib.infrastructure.file_resolver import FileResolver
from _lib.infrastructure.image_loader import ImageLoader


class FakeModel:
    def encode_images(self, images):
        return np.array([[float(image.mean()) + 1, 1] for image in images])

    def shutdown(self):
        pass


class PipelineTest(unittest.TestCase):
    def test_originals_are_clustered_and_cache_is_reused(self):
        config = ConfigManager(SCRIPT_DIR / "_lib" / "config.toml").config
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "JPG").mkdir()
            names = ["one.jpg", "two.jpg"]
            for name, value in zip(names, [40, 41]):
                image = np.full((32, 32, 3), value, np.uint8)
                self.assertTrue(cv2.imwrite(str(root / "JPG" / name), image))
            (root / "info_faces.json").write_text(json.dumps({name: {} for name in names}), encoding="utf-8")

            with patch("_lib.application.pipeline.ModelFactory.create", return_value=FakeModel()) as create:
                run_pipeline(root, config, workers=1, batch_size=2)
                run_pipeline(root, config, workers=1, batch_size=2)
                self.assertEqual(create.call_count, 1)

            data = json.loads((root / "info_faces.json").read_text(encoding="utf-8"))
            self.assertTrue(all("location_cluster" in data[name] for name in names))
            self.assertTrue((root / "_Embeddings" / "location_index_clustering.json").is_file())
            self.assertTrue((root / "_Cache" / "image_clustering_locations3" / "manifest.json").is_file())
            self.assertFalse((root / "Masks").exists())

    def test_masks_are_selected_per_image_and_cache_is_invalidated(self):
        config = ConfigManager(SCRIPT_DIR / "_lib" / "config.toml").config
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "JPG").mkdir()
            mask_dir = root / "Masks" / "Cutout"
            mask_dir.mkdir(parents=True)
            for name in ("one.jpg", "two.jpg"):
                cv2.imwrite(str(root / "JPG" / name), np.full((32, 32, 3), 50, np.uint8))
            (root / "info_faces.json").write_text('{"one.jpg": {}, "two.jpg": {}}', encoding="utf-8")
            mask = mask_dir / "one_rmbg.jpg"
            cv2.imwrite(str(mask), np.full((32, 32, 3), 100, np.uint8))
            paths = sorted((root / "JPG").iterdir())
            resolved = FileResolver().resolve(paths, mask_dir)
            self.assertEqual([item.input_path for item in resolved], [mask, paths[1]])

            with patch("_lib.application.pipeline.ModelFactory.create", return_value=FakeModel()) as create:
                run_pipeline(root, config, workers=1, batch_size=2)
                run_pipeline(root, config, workers=1, batch_size=2)
                self.assertEqual(create.call_count, 1)
                mask.unlink()
                run_pipeline(root, config, workers=1, batch_size=2)
                self.assertEqual(create.call_count, 2)

    def test_alpha_is_composited_for_png_masks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "mask.png"
            pixels = np.array([[[10, 20, 30, 0], [40, 50, 60, 255]]], dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(path), pixels))
            result = ImageLoader().load(path, composite_alpha=True)
            np.testing.assert_array_equal(result, [[[255, 255, 255], [40, 50, 60]]])

    def test_ambiguous_mask_fails_before_processing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            original = root / "one.jpg"
            original.touch()
            (root / "one_rmbg.png").touch()
            (root / "one_rmbg.jpg").touch()
            with self.assertRaisesRegex(ValueError, "Несколько масок"):
                FileResolver().resolve([original], root)

    def test_legacy_mask_name_is_resolved(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            original = root / "one.jpg"
            mask_dir = root / "masks"
            mask_dir.mkdir()
            mask = mask_dir / "one_BiRefNet-portrait_output.jpg"
            mask.touch()
            self.assertEqual(FileResolver().resolve([original], mask_dir)[0].input_path, mask)

    def test_mask_cannot_belong_to_two_originals(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            mask_dir = root / "masks"
            mask_dir.mkdir()
            (mask_dir / "one_rmbg.jpg").touch()
            with self.assertRaisesRegex(ValueError, "нескольким оригиналам"):
                FileResolver().resolve([root / "one.jpg", root / "one.png"], mask_dir)


if __name__ == "__main__":
    unittest.main()
