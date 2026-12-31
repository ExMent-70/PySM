"""Проверка дерева рабочих папок на временных шаблонах и сессиях."""

from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.Workflow2.Tools.session_create import run_session_create as script


class SessionReportTests(unittest.TestCase):
    """Проверяет состав, вложенность и статусы папок после копирования."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        templates = self.root / "_TEMPLATE_"
        self.session_template = templates / "_TEMPLATE_SESSION_"
        self.album_template = templates / "_TEMPLATE_ALBUM_"
        (self.session_template / "Capture").mkdir(parents=True)
        (self.session_template / "Output").mkdir()
        (self.session_template / "_TEMPLATE_SESSION_.cosessiondb").write_bytes(b"db")
        (self.album_template / "Альбом" / "Фото & текст").mkdir(parents=True)
        (self.album_template / "Альбом" / "Фото & текст" / "layout.txt").write_bytes(b"new")
        self.config = Namespace(
            wf_session_name="11 А & Б",
            wf_session_path=self.root / "RAW",
            wf_psd_path=self.root / "PSD",
            wf_overwrite_session=False,
            wf_overwrite_album=False,
        )
        self.config.wf_session_path.mkdir()
        self.config.wf_psd_path.mkdir()
        self.session = self.config.wf_session_path / self.config.wf_session_name
        self.album = self.config.wf_psd_path / self.config.wf_session_name

    def run_session(self):
        """Запускает штатное копирование и сохраняет дерево, переданное API PySM."""
        add_section = script.StandardTreeBuilder.add_section
        with (
            patch.object(script, "SCRIPT_DIR", self.root),
            patch.object(script, "get_config", return_value=self.config),
            patch.object(script.pysm_context, "log_html") as log,
            patch.object(script.StandardTreeBuilder, "add_section", autospec=True, side_effect=add_section) as section,
            self.assertRaises(SystemExit) as exit_info,
        ):
            script.main()
        self.assertEqual(exit_info.exception.code, 0)
        log.assert_called_once()
        section.assert_called_once()
        report = log.call_args.args[0]
        self.assertIn("Рабочие папки и файлы", report)
        self.assertIn("Фотосессия: <b>11 А &amp; Б</b>", report)
        return report, section.call_args.args[2]

    def test_new_session_includes_empty_and_nested_folders_but_no_files(self):
        report, roots = self.run_session()
        self.assertIn("Создано папок: <b>6</b>, уже существовало: <b>0</b>", report)
        self.assertEqual([node.path for node in roots], [self.session, self.album])
        self.assertEqual([node.name for node in roots[0].children], ["Capture", "Output"])
        album, = roots[1].children
        photos, = album.children
        self.assertEqual(photos.path, self.album / "Альбом" / "Фото & текст")
        self.assertEqual(photos.description, "Создана")
        self.assertIn("Фото &amp; текст", report)
        self.assertIn(photos.path.resolve().as_uri(), report)
        self.assertNotIn("layout.txt", report)
        self.assertNotIn(".cosessiondb", report)
        self.assertTrue((self.session / "11 А & Б.cosessiondb").is_file())

    def test_repeat_run_counts_new_template_folders_only(self):
        self.run_session()
        (self.session / "Capture" / "Посторонняя").mkdir()
        (self.session_template / "Capture" / "Новая").mkdir()
        layout = self.album / "Альбом" / "Фото & текст" / "layout.txt"
        layout.write_bytes(b"old")
        report, roots = self.run_session()
        self.assertIn("Создано папок: <b>1</b>, уже существовало: <b>6</b>", report)
        self.assertNotIn("Посторонняя", report)
        capture = roots[0].children[0]
        self.assertEqual(capture.description, "Уже существовала")
        self.assertEqual(capture.children[0].description, "Создана")
        self.assertEqual(layout.read_bytes(), b"old")
        self.config.wf_overwrite_album = True
        report, _ = self.run_session()
        self.assertIn("Создано папок: <b>0</b>, уже существовало: <b>7</b>", report)
        self.assertEqual(layout.read_bytes(), b"new")

    def test_shared_root_and_overlapping_subfolders_are_counted_once(self):
        self.config.wf_psd_path = self.config.wf_session_path
        (self.album_template / "Output" / "Печать").mkdir(parents=True)
        report, roots = self.run_session()
        self.assertIn("Создано папок: <b>6</b>, уже существовало: <b>0</b>", report)
        root, = roots
        self.assertEqual(root.name, "Фотосессия<br>и альбом")
        self.assertEqual([n.name for n in root.children], ["Capture", "Output", "Альбом"])
        self.assertEqual(root.children[1].children[0].path, self.session / "Output" / "Печать")

    def test_database_rename_error_is_included_in_summary(self):
        with patch.object(Path, "rename", side_effect=PermissionError("denied")):
            report, roots = self.run_session()
        self.assertIn("ошибок: <b>1</b>", report)
        self.assertEqual(len(roots), 2)
