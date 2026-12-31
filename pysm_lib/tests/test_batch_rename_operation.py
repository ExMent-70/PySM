"""Тесты сортировки и построения плана пакетного переименования."""

from __future__ import annotations

import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from pysm_lib import pysm_operations


class TqdmStub:
    """Минимальная замена tqdm для детерминированных тестов."""

    def __init__(self, iterable=None, *args, **kwargs):
        self.iterable = iterable if iterable is not None else ()

    def __iter__(self):
        return iter(self.iterable)

    def set_postfix(self, *args, **kwargs) -> None:
        return None

    @staticmethod
    def write(*args, **kwargs) -> None:
        return None


class BatchRenameOperationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir_context = tempfile.TemporaryDirectory()
        self.source_dir = pathlib.Path(self.temp_dir_context.name)
        self.html_messages: list[str] = []

    def tearDown(self) -> None:
        self.temp_dir_context.cleanup()

    def _run_operation(
        self,
        *,
        template: str = "RAW_%index%%ext%",
        sort_method: str = "modified_time",
        on_conflict: str = "error",
        dry_run: bool = False,
    ) -> int:
        with (
            patch.object(pysm_operations, "tqdm", TqdmStub),
            patch.object(
                pysm_operations.pysm_context,
                "log_html",
                side_effect=self.html_messages.append,
            ),
            patch.object(pysm_operations.pysm_context, "log_link") as log_link,
        ):
            result = pysm_operations.perform_batch_rename_operation(
                source_dir_str=str(self.source_dir),
                include_patterns=["*.CR3"],
                rename_template=template,
                start_index=1,
                index_digits=4,
                on_conflict=on_conflict,
                dry_run=dry_run,
                sort_method=sort_method,
                lowercase_extension=True,
                sanitize_filename=True,
            )
            log_link.assert_not_called()
            return result

    def _create_file(self, name: str, content: str) -> pathlib.Path:
        path = self.source_dir / name
        path.write_text(content, encoding="utf-8")
        return path

    def test_modified_time_controls_final_index_order(self) -> None:
        newest = self._create_file("first.CR3", "newest")
        oldest = self._create_file("second.CR3", "oldest")
        middle = self._create_file("third.CR3", "middle")
        base_ns = 1_700_000_000_000_000_000
        os.utime(newest, ns=(base_ns + 300, base_ns + 300))
        os.utime(oldest, ns=(base_ns + 100, base_ns + 100))
        os.utime(middle, ns=(base_ns + 200, base_ns + 200))

        result = self._run_operation(sort_method="modified_time")

        self.assertEqual(result, 0)
        self.assertEqual(
            [
                (self.source_dir / "RAW_0001.cr3").read_text(encoding="utf-8"),
                (self.source_dir / "RAW_0002.cr3").read_text(encoding="utf-8"),
                (self.source_dir / "RAW_0003.cr3").read_text(encoding="utf-8"),
            ],
            ["oldest", "middle", "newest"],
        )

    def test_created_time_controls_final_index_order(self) -> None:
        files = [
            self._create_file("third.CR3", "third"),
            self._create_file("first.CR3", "first"),
            self._create_file("second.CR3", "second"),
        ]
        expected_contents = [
            path.read_text(encoding="utf-8")
            for path in sorted(
                files,
                key=lambda path: (path.stat().st_ctime_ns, path.name.lower()),
            )
        ]

        result = self._run_operation(sort_method="created_time")

        self.assertEqual(result, 0)
        actual_contents = [
            (self.source_dir / f"RAW_{index:04d}.cr3").read_text(encoding="utf-8")
            for index in range(1, 4)
        ]
        self.assertEqual(actual_contents, expected_contents)

    def test_dry_run_plan_does_not_probe_each_target_path(self) -> None:
        self._create_file("first.CR3", "first")
        self._create_file("second.CR3", "second")

        # StandardTreeBuilder проверяет только папку, на которую ведёт ссылка.
        def only_source(method):
            def checked(path, *args, **kwargs):
                self.assertEqual(path, self.source_dir)
                return method(path, *args, **kwargs)
            return checked

        with (
            patch.object(pathlib.Path, "resolve", only_source(pathlib.Path.resolve)),
            patch.object(pathlib.Path, "exists", only_source(pathlib.Path.exists)),
        ):
            result = self._run_operation(dry_run=True)

        self.assertEqual(result, 0)
        report = self.html_messages[-1]
        self.assertIn("Запланировано переименований: <b>2</b>", report)
        self.assertIn("Файлы не изменены", report)
        self.assertNotIn("Переименовано:", report)
        self.assertIn(self.source_dir.resolve().as_uri(), report)

    def test_rename_report_has_counts_and_one_folder(self) -> None:
        self._create_file("IMG.CR3", "photo")
        self.assertEqual(self._run_operation(), 0)
        report = self.html_messages[-1]
        self.assertIn("Найдено файлов для переименования: <b>1 (*.CR3)</b>", report)
        self.assertIn("Переименовано: <b>1</b>, пропущено: <b>0</b>, ошибок: <b>0</b>", report)
        self.assertIn("Рабочие папки и файлы", report)
        self.assertIn("Исходная<br>папка", report)
        self.assertNotIn("Целевая<br>папка", report)
        self.assertEqual(report.count("<table "), 1)

    def test_rename_report_when_nothing_needs_renaming(self) -> None:
        self.assertEqual(self._run_operation(), 0)
        self.assertIn("Найдено файлов для переименования: <b>0", self.html_messages[-1])
        self._create_file("RAW_0001.cr3", "photo")
        self.assertEqual(self._run_operation(), 0)
        self.assertIn("Переименовано: <b>0</b>, пропущено: <b>1</b>", self.html_messages[-1])

    def test_interrupted_rename_counts_only_completed_files(self) -> None:
        self._create_file("A.CR3", "first")
        self._create_file("B.CR3", "second")
        rename = pathlib.Path.rename

        def fail_on_second(path, target):
            if target.name == "RAW_0002.cr3":
                raise PermissionError("denied")
            return rename(path, target)

        with patch.object(pathlib.Path, "rename", fail_on_second):
            self.assertEqual(self._run_operation(sort_method="name"), 1)
        self.assertTrue((self.source_dir / "RAW_0001.cr3").is_file())
        self.assertTrue((self.source_dir / "B.CR3").is_file())
        self.assertIn("Переименовано: <b>1</b>", self.html_messages[-1])
        self.assertIn("ошибок: <b>1</b>", self.html_messages[-1])

    def test_inaccessible_report_path_preserves_result(self) -> None:
        self._create_file("A.CR3", "photo")
        with patch.object(pathlib.Path, "resolve", side_effect=PermissionError("denied")):
            self.assertEqual(self._run_operation(), 0)
        self.assertIn("Переименовано: <b>1</b>", self.html_messages[-1])
        self.assertIn("Не удалось показать рабочие папки", self.html_messages[-1])

    def test_directory_snapshot_detects_external_target_conflict(self) -> None:
        self._create_file("first.CR3", "first")
        (self.source_dir / "RAW_0001.cr3").mkdir()

        result = self._run_operation(
            sort_method="name",
            on_conflict="error",
            dry_run=True,
        )

        self.assertEqual(result, 1)
        self.assertIn("План переименования содержит ошибки", "\n".join(self.html_messages))
        self.assertIn("ошибок: <b>1</b>", self.html_messages[-1])

    def test_rename_conflicts_use_distinct_assigned_targets(self) -> None:
        self._create_file("first.CR3", "first")
        self._create_file("second.CR3", "second")
        self._create_file("third.CR3", "third")

        result = self._run_operation(
            template="same%ext%",
            sort_method="name",
            on_conflict="rename",
            dry_run=True,
        )

        self.assertEqual(result, 0)
        preview = "\n".join(self.html_messages)
        self.assertIn("same.cr3", preview)
        self.assertIn("same (1).cr3", preview)
        self.assertIn("same (2).cr3", preview)


if __name__ == "__main__":
    unittest.main()
