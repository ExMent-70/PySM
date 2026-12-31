"""Итоговые отчёты одиночных операций с файлами на временных данных."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pysm_lib import pysm_operations as operations


class FileOperationReportTests(unittest.TestCase):
    """Проверяет пути в таблице, счётчики и фактический результат операции."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "Фото & текст.txt"
        self.src.write_bytes(b"source")

    def run_operation(self, mode, dst=None, *, overwrite=False, expected_code=0):
        """Проверяет общую часть отчёта и возвращает HTML для проверок режима."""
        with patch.object(operations.pysm_context, "log_html") as log:
            code = operations.perform_file_operation(
                mode, str(self.src), str(dst) if dst else None, overwrite, create_parents=True
            )
        self.assertEqual(code, expected_code)
        log.assert_called_once()
        report = log.call_args.args[0]
        self.assertEqual(report.count("<table "), 1)
        self.assertIn("Рабочие папки и файлы", report)
        self.assertIn("Исходный<br>файл", report)
        self.assertIn(self.src.resolve().as_uri(), report)
        self.assertIn(f"ошибок: <b>{expected_code}</b>", report)
        return report

    def test_copy_to_new_file(self):
        dst = self.root / "Копии" / "Новое имя.txt"
        report = self.run_operation("copy", dst)
        self.assertIn("Найдено файлов для копирования: <b>1</b>", report)
        self.assertIn("Скопировано: <b>1</b>", report)
        self.assertIn("Целевой<br>файл", report)
        self.assertIn(dst.resolve().as_uri(), report)
        self.assertEqual(dst.read_bytes(), self.src.read_bytes())

    def test_copy_to_folder_links_to_file(self):
        folder = self.root / "Архив"
        folder.mkdir()
        report = self.run_operation("copy", folder, overwrite=True)
        self.assertIn((folder / self.src.name).resolve().as_uri(), report)
        self.assertNotIn(f'href="{folder.resolve().as_uri()}"', report)

    def test_move_and_rename_show_old_and_new_paths(self):
        for mode, result in (("move", "Перемещено"), ("rename", "Переименовано")):
            with self.subTest(mode=mode):
                self.src.write_bytes(b"source")
                dst = self.root / f"{mode}.txt"
                report = self.run_operation(mode, dst)
                self.assertFalse(self.src.exists())
                self.assertEqual(dst.read_bytes(), b"source")
                self.assertIn(f"{result}: <b>1</b>", report)
                self.assertIn(dst.resolve().as_uri(), report)
                self.assertIn("Отсутствует", report)
                self.assertNotIn("НЕ НАЙДЕНО", report)

    def test_delete_ignores_destination(self):
        unused = self.root / "unused.txt"
        unused.touch()
        report = self.run_operation("delete", unused)
        self.assertFalse(self.src.exists())
        self.assertTrue(unused.exists())
        self.assertIn("Удалено: <b>1</b>", report)
        self.assertNotIn("Целевой<br>файл", report)
        self.assertNotIn("unused.txt", report)
        self.assertNotIn("НЕ НАЙДЕНО", report)

    def test_conflict_reports_error_without_overwriting(self):
        dst = self.root / "existing.txt"
        dst.write_bytes(b"original")
        report = self.run_operation("move", dst, expected_code=1)
        self.assertIn("Перемещено: <b>0</b>", report)
        self.assertIn("перезапись запрещена", report)
        self.assertIn(dst.resolve().as_uri(), report)
        self.assertEqual(self.src.read_bytes(), b"source")
        self.assertEqual(dst.read_bytes(), b"original")

    def test_missing_file_is_reported_as_error(self):
        self.src = self.root / "нет & файла.txt"
        report = self.run_operation("delete", expected_code=1)
        self.assertIn("Найдено файлов для удаления: <b>0</b>", report)
        self.assertIn("Удалено: <b>0</b>", report)
        self.assertIn("Исходный файл не найден", report)
        self.assertIn("нет &amp; файла.txt", report)
        self.assertIn("НЕ НАЙДЕНО", report)
