"""Проверки отчётов копирования и перемещения на временных папках."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pysm_lib import pysm_operations as operations


class DirectoryReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "Фото 1"
        self.source.mkdir()
        self.dest = Path(temp.name) / "Копии"

    def transfer(self, mode, *, copy_base=False, expected_code=0):
        with (
            patch.object(operations.pysm_context, "log_html") as log,
            patch.object(operations.pysm_context, "log_link") as link,
        ):
            code = operations.perform_directory_operation(
                str(self.source), str(self.dest), mode, "skip", 1, copy_base, ["*.jpg"]
            )
        self.assertEqual(code, expected_code)
        link.assert_not_called()
        report = log.call_args.args[0]
        self.assertEqual(report.count("Рабочие папки и файлы"), 1)
        self.assertIn("Исходная<br>папка", report)
        self.assertIn("Целевая<br>папка", report)
        self.assertIn(self.source.resolve().as_uri(), report)
        target = self.dest / self.source.name if copy_base else self.dest
        self.assertIn(target.resolve().as_uri(), report)
        return report

    def test_copy_shows_actual_destination_and_skipped_files(self):
        target = self.dest / self.source.name
        target.mkdir(parents=True)
        (target / "old.jpg").touch()
        for name in ("old.jpg", "new.jpg", "keep.txt"):
            (self.source / name).touch()
        report = self.transfer("copy", copy_base=True)
        self.assertIn("Найдено файлов для копирования: <b>2 (*.jpg)</b>", report)
        self.assertIn("Скопировано: <b>1</b>, пропущено: <b>1</b>, ошибок: <b>0</b>", report)
        self.assertTrue((target / "new.jpg").exists())

    def test_move_all_does_not_mark_removed_source_as_error(self):
        (self.source / "photo.jpg").touch()
        report = self.transfer("move")
        self.assertFalse(self.source.exists())
        self.assertIn("Перемещено: <b>1</b>", report)
        self.assertIn("Удалено пустых папок: <b>1</b>", report)
        self.assertIn("Отсутствует", report)
        self.assertNotIn("НЕ НАЙДЕНО", report)

    def test_empty_selection_respects_base_folder_option(self):
        report = self.transfer("copy")
        self.assertIn("Найдено файлов для копирования: <b>0", report)
        self.assertFalse(self.dest.exists())
        self.transfer("copy", copy_base=True)
        self.assertTrue((self.dest / self.source.name).is_dir())

    def test_move_failure_reports_error(self):
        (self.source / "photo.jpg").touch()
        with patch.object(operations.shutil, "move", side_effect=PermissionError("denied")):
            report = self.transfer("move", expected_code=1)
        self.assertIn("Перемещено: <b>0</b>, пропущено: <b>0</b>, ошибок: <b>1</b>", report)
        self.assertTrue((self.source / "photo.jpg").exists())
