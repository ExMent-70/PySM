"""Проверки экспорта и обработки существующих JPEG на временных файлах."""

import importlib
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

context_module = importlib.import_module("pysm_lib.pysm_context")

from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "run_raw2jpeg.py"
spec = importlib.util.spec_from_file_location("raw2jpeg_test", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ExistingJpegTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.output = self.root / "output"
        self.source.mkdir()
        self.output.mkdir()
        self.raw = self.source / "photo.CR3"
        self.raw.write_bytes(b"synthetic")
        self.jpg = self.output / "photo.jpg"

    def exporter(self, mode):
        exporter = module.ImageExporter(90, 100, mode)
        exporter.extractors[".cr3"] = Mock()
        exporter.extractors[".cr3"].extract.return_value = Image.new("RGB", (2, 2), "red")
        return exporter

    def run_export(self, exporter, keep_structure=False):
        return exporter.export_file(self.raw, self.source, self.output, keep_structure)

    def test_jpeg_export_applies_orientation_size_quality_and_profile(self):
        source = self.source / "Кадр.JpEg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (600, 400), "blue").save(
            source, quality=99, exif=exif, icc_profile=b"test-profile",
        )
        original = source.read_bytes()
        tables = []
        for quality in (45, 95):
            exporter = module.ImageExporter(quality, 200)
            status, detail = exporter.export_file(source, self.source, self.output, False)
            self.assertEqual(status, "success", detail)
            with Image.open(self.output / "Кадр.jpg") as image:
                self.assertEqual(image.size, (133, 200))
                self.assertEqual(image.getexif().get(274, 1), 1)
                self.assertEqual(image.info["icc_profile"], b"test-profile")
                tables.append(image.quantization[0])
        self.assertGreater(sum(tables[0]), sum(tables[1]))
        self.assertEqual(source.read_bytes(), original)

    def test_same_folders_are_rejected_before_scanning(self):
        for mode in ("raw", "psd", "jpg", "all"):
            args = [
                "raw2jpeg", "--input_dir", str(self.source),
                "--output_dir", str(self.source / ".." / "source"), "--a_r2j_image_type", mode,
            ]
            with self.subTest(mode=mode), patch.object(module, "IS_MANAGED_RUN", False), \
                 patch.object(sys, "argv", args), patch.object(module, "get_files_to_process") as scan, \
                 self.assertLogs(module.logger, level="ERROR") as logs, self.assertRaises(SystemExit) as result:
                module.main()
            self.assertEqual(result.exception.code, 1)
            self.assertIn("папки должны быть разными", logs.output[0])
            scan.assert_not_called()

    def test_jpg_mode_with_nested_output(self):
        self.check_nested_export("jpg")

    def test_all_mode_with_nested_output(self):
        self.check_nested_export("all")

    def check_nested_export(self, mode):
        """В каждом режиме используем отдельную папку без результатов других запусков."""
        nested = self.source / "кадры"
        nested.mkdir()
        Image.new("RGB", (80, 40)).save(nested / "small.JPG")
        Image.new("RGB", (240, 120)).save(self.source / "large.jpeg")
        (self.source / "layer.psd").touch()
        output = self.source / "export"
        output.mkdir()
        (output / "old.jpg").write_bytes(b"not an input")
        args = [
            "raw2jpeg", "--input_dir", str(self.source), "--output_dir", str(output),
            "--a_r2j_image_type", mode, "--a_r2j_preview_size", "100",
            "--recursive_read", "--keep_structure", "--all_threads", "2",
        ]
        with patch.object(module, "IS_MANAGED_RUN", False), \
             patch.object(sys, "argv", args), patch.object(module, "tqdm"), \
             patch.object(module.RawExtractor, "extract", return_value=Image.new("RGB", (4, 4))), \
             patch.object(module.PsdExtractor, "extract", return_value=Image.new("RGB", (8, 8))):
            module.main()
        with Image.open(output / "кадры" / "small.jpg") as image:
            self.assertEqual(image.size, (80, 40))
        with Image.open(output / "large.jpg") as image:
            self.assertEqual(image.size, (100, 50))
        self.assertFalse((output / "export").exists())
        self.assertEqual((output / "photo.jpg").exists(), mode == "all")
        self.assertEqual((output / "layer.jpg").exists(), mode == "all")

    def test_broken_jpeg_does_not_replace_existing_result(self):
        source = self.source / "photo.JPEG"
        source.write_bytes(b"broken")
        self.jpg.write_bytes(b"existing")
        for mode, expected in (("skip", "skipped"), ("overwrite", "error")):
            with self.subTest(mode=mode):
                status, _ = self.exporter(mode).export_file(source, self.source, self.output, False)
                self.assertEqual(status, expected)
                self.assertEqual(self.jpg.read_bytes(), b"existing")

    def test_real_psd_export_keeps_profile_and_ignores_thumbnail(self):
        from PIL import ImageCms
        from psd_tools import PSDImage
        from psd_tools.constants import Resource
        from psd_tools.psd.image_resources import ImageResource

        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        path = self.source / "photo.psd"
        document = PSDImage.new("RGB", (400, 200), color=(255, 0, 0))
        document.image_resources[Resource.ICC_PROFILE] = ImageResource(
            key=Resource.ICC_PROFILE, data=profile,
        )
        document.save(path)
        with patch("pysm_lib.psd_decoder._thumbnail") as thumbnail:
            status, detail = self.exporter("overwrite").export_file(path, self.source, self.output, False)
            self.assertEqual(status, "success", detail)
            thumbnail.assert_not_called()
        with Image.open(self.jpg) as image:
            self.assertEqual(image.size, (100, 50))
            self.assertEqual(image.info["icc_profile"], profile)
            self.assertEqual(image.info["dpi"], (300, 300))

    def test_skip_preserves_existing_jpeg_without_extraction(self):
        self.jpg.write_bytes(b"existing")
        exporter = self.exporter("skip")
        status, _ = self.run_export(exporter)
        self.assertEqual(status, "skipped")
        self.assertEqual(self.jpg.read_bytes(), b"existing")
        exporter.extractors[".cr3"].extract.assert_not_called()

    def test_skip_creates_missing_jpeg(self):
        status, _ = self.run_export(self.exporter("skip"))
        self.assertEqual(status, "success")
        with Image.open(self.jpg) as image:
            self.assertEqual(image.format, "JPEG")

    def test_overwrite_replaces_existing_jpeg(self):
        self.jpg.write_bytes(b"existing")
        status, _ = self.run_export(self.exporter("overwrite"))
        self.assertEqual(status, "success")
        with Image.open(self.jpg) as image:
            self.assertEqual(image.format, "JPEG")

    def test_file_created_during_extraction_is_not_overwritten(self):
        exporter = self.exporter("skip")
        def extract(_path):
            self.jpg.write_bytes(b"created elsewhere")
            return Image.new("RGB", (2, 2), "red")
        exporter.extractors[".cr3"].extract.side_effect = extract
        status, _ = self.run_export(exporter)
        self.assertEqual(status, "skipped")
        self.assertEqual(self.jpg.read_bytes(), b"created elsewhere")

    def test_failed_new_jpeg_is_removed(self):
        with patch.object(Image.Image, "save", side_effect=OSError("save failed")):
            status, _ = self.run_export(self.exporter("skip"))
        self.assertEqual(status, "error")
        self.assertFalse(self.jpg.exists())

    def test_skip_uses_relative_folder_when_preserving_structure(self):
        sub = self.source / "nested"
        sub.mkdir()
        self.raw = sub / "photo.CR3"
        self.raw.write_bytes(b"synthetic")
        target = self.output / "nested" / "photo.jpg"
        target.parent.mkdir()
        target.write_bytes(b"existing nested")
        exporter = self.exporter("skip")
        status, _ = self.run_export(exporter, keep_structure=True)
        self.assertEqual(status, "skipped")
        self.assertEqual(target.read_bytes(), b"existing nested")
        exporter.extractors[".cr3"].extract.assert_not_called()

    def test_cli_default_and_choices(self):
        for mode in (None, "skip", "overwrite"):
            args = ["raw2jpeg", "--input_dir", str(self.source), "--output_dir", str(self.output)]
            if mode is not None:
                args.extend(["--a_r2j_existing_file", mode])
            with self.subTest(mode=mode), patch.object(module, "IS_MANAGED_RUN", False), \
                 patch.object(sys, "argv", args):
                self.assertEqual(module.get_config().a_r2j_existing_file, mode or "overwrite")

    def test_managed_choice_is_not_resolved_as_path(self):
        class FakeContext:
            is_managed = True
            def get(self, key, default=None):
                return default
            def resolve_template(self, value):
                return value
            def resolve_path(self, value):
                return Path("C:/collection") / value

        for mode, image_type in ((None, "raw"), ("skip", "jpg"), ("overwrite", "all")):
            args = ["raw2jpeg", "--input_dir", str(self.source), "--output_dir", str(self.output),
                    "--a_r2j_image_type", image_type]
            if mode is not None:
                args.extend(["--a_r2j_existing_file", mode])
            with self.subTest(mode=mode), patch.object(module, "IS_MANAGED_RUN", True), \
                 patch.object(context_module, "pysm_context", FakeContext()), \
                 patch.object(sys, "argv", args):
                config = module.get_config()
                self.assertEqual(config.a_r2j_image_type, image_type)
                self.assertEqual(config.a_r2j_existing_file, mode or "overwrite")
                module.ImageExporter(90, 100, config.a_r2j_existing_file)

    def test_managed_choice_can_come_from_context_template(self):
        class FakeContext:
            is_managed = True
            def get(self, key, default=None):
                return "{chosen_mode}" if key == "a_r2j_existing_file" else default
            def resolve_template(self, value):
                return "skip" if value == "{chosen_mode}" else value
            def resolve_path(self, value):
                return Path("C:/collection") / value

        args = ["raw2jpeg", "--input_dir", str(self.source), "--output_dir", str(self.output)]
        with patch.object(module, "IS_MANAGED_RUN", True), \
             patch.object(context_module, "pysm_context", FakeContext()), \
             patch.object(sys, "argv", args):
            self.assertEqual(module.get_config().a_r2j_existing_file, "skip")

    def test_summary_counts_success_skip_and_error(self):
        self.jpg.write_bytes(b"existing")
        (self.source / "new.CR3").write_bytes(b"synthetic")
        (self.source / "failed.CR3").write_bytes(b"synthetic")
        config = SimpleNamespace(
            input_dir=str(self.source), output_dir=str(self.output),
            a_r2j_image_type="raw", recursive_read=False, keep_structure=False,
            a_r2j_jpeg_quality=90, a_r2j_preview_size=100,
            a_r2j_existing_file="skip", all_threads=2,
        )
        def extract(_self, source):
            if source.name == "failed.CR3":
                raise ValueError("synthetic error")
            return Image.new("RGB", (2, 2), "red")
        progress = MagicMock()
        progress.__enter__.return_value = progress
        progress.__exit__.return_value = False
        with patch.object(module, "get_config", return_value=config), \
             patch.object(module.RawExtractor, "extract", extract), \
             patch.object(module, "tqdm", return_value=progress), \
             patch.object(module, "build_ui_report"), \
             patch.object(module, "IS_MANAGED_RUN", True), \
             self.assertLogs(module.logger, level="INFO") as logs:
            with self.assertRaises(SystemExit) as result:
                module.main()
        self.assertEqual(result.exception.code, 1)
        message = " ".join(logs.output)
        self.assertIn("создано или перезаписано jpeg: <b>1</b>", message.lower())
        self.assertIn("пропущено (jpeg уже существует): <b>1</b>", message.lower())
        self.assertIn("ошибок: <b>1</b>", message)
        self.assertEqual(self.jpg.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
