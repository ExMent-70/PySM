"""Synthetic search and offscreen confirmation regressions; no real photo data."""

import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Event
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent))

from PySide6.QtGui import QDropEvent, QImage, QPixmap
from PySide6.QtCore import QMimeData, QPointF, QRect, QSize, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QLabel, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QProgressBar,
)

from run_cluster_editor import MainWindow
from _lib.data_manager import ClusterDataManager
from _lib.data_models import Face, ImageRecord
from _lib.editor_dialogs import FaceSelectorDialog
from _lib.editor_widgets import ClusterDropListWidget, ImageDragListWidget
from _lib.similar_faces import FaceAddress, FaceEmbeddingIndex, SearchCancelled, SimilarFace, face_address
from _lib.similar_faces_controller import SimilarFacesController
from _lib.similar_faces_dialog import BatchFaceDelegate, SimilarFacesDialog
from pysm_lib.pysm_image_cache import AsyncImageLoader, QtImageCache


def write_embeddings(root, vectors, index):
    import numpy as np

    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "faces_embeddings.npy", np.asarray(vectors, dtype=float))
    (root / "faces_index.json").write_text(json.dumps(index), encoding="utf-8")


def record(name, faces, portrait=False):
    return ImageRecord(name, faces, (100, 100), face_count=len(faces), image_type="portrait" if portrait else "group")


class SearchTests(unittest.TestCase):
    def test_fixed_samples_do_not_expand_transitively(self):
        import numpy as np

        # A->B and B->C pass; A->C does not. C must not join through B.
        vectors = [[np.cos(x), np.sin(x)] for x in (0.0, 0.6, 1.2)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_embeddings(root, vectors, {"seed.jpg": [0], "b.jpg": [1], "c.jpg": [2]})
            index = FaceEmbeddingIndex()
            index.load(root, Event())
            hits, skipped = index.search(
                (FaceAddress("seed.jpg", 0, 0),),
                (FaceAddress("b.jpg", 0, 0), FaceAddress("c.jpg", 0, 0)), 0.2, Event(),
            )
            self.assertEqual([hit.address.filename for hit in hits], ["b.jpg"])
            self.assertEqual(skipped, 0)

    def test_multiple_seeds_deduplicate_and_sort_and_keep_original_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_embeddings(root, [[1, 0], [0, 1], [1, 1]], {"a": [0], "b": [1], "photo": [2, 0]})
            index = FaceEmbeddingIndex()
            index.load(root, Event())
            exact = FaceAddress("photo", 0, 1)
            near = FaceAddress("photo", 1, 0)
            hits, _ = index.search((FaceAddress("a", 0, 0), FaceAddress("b", 0, 0)), (near, exact, near), 0.3, Event())
            self.assertEqual([hit.address for hit in hits], [exact, near])
            self.assertEqual(hits[0].distance, 0.0)

    def test_invalid_vectors_indices_threshold_and_cancellation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_embeddings(root, [[1, 0], [0, 0], [float("nan"), 1]], {"a": [0], "bad": [1, 2, -1, True, 99]})
            index = FaceEmbeddingIndex()
            index.load(root, Event())
            hits, skipped = index.search((FaceAddress("a", 0, 0),), tuple(FaceAddress("bad", i, i) for i in range(6)), 1, Event())
            self.assertEqual((hits, skipped), ([], 6))
            with self.assertRaises(ValueError):
                index.search((FaceAddress("bad", 0, 0),), (), 0.3, Event())
            with self.assertRaises(ValueError):
                index.search((), (), float("nan"), Event())
            cancel = Event()
            cancel.set()
            with self.assertRaises(SearchCancelled):
                index.search((FaceAddress("a", 0, 0),), (), 0.3, cancel)

    def test_threshold_boundary_and_cache_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_embeddings(root, [[1, 0], [0, 1]], {"a": [0], "b": [1]})
            index = FaceEmbeddingIndex()
            index.load(root, Event())
            args = ((FaceAddress("a", 0, 0),), (FaceAddress("b", 0, 0),))
            self.assertEqual(len(index.search(*args, 1.0, Event())[0]), 1)
            self.assertEqual(len(index.search(*args, 0.99, Event())[0]), 0)
            write_embeddings(root, [[1, 0], [1, 0], [1, 0]], {"a": [0], "b": [1]})
            index.load(root, Event())
            self.assertEqual(len(index.search(*args, 0.0, Event())[0]), 1)

    def test_address_uses_persisted_index_including_zero(self):
        face = Face([0, 0, 1, 1], face_index=0)
        self.assertEqual(face_address("a", 5, face).slot, 0)
        face.face_index = None
        face.embedding_key = "a::3"
        self.assertEqual(face_address("a", 1, face).slot, 3)


class WindowHarness(QMainWindow):
    """Minimal real Qt parent using the production data manager and strategy."""

    def __init__(self, root):
        super().__init__()
        roster = root / "test.list"
        roster.write_text(json.dumps({"schema": 2, "list_id": "A7K3", "students": [{"student_id": "A7K3-S001", "surname": "Иванов", "name": "Иван"}]}), encoding="utf-8")
        self.data_manager = ClusterDataManager(root, mode="matches", student_list_file=roster)
        self.target = {"name": "Иван Иванов", "student_id": "A7K3-S001"}
        self.spin_similarity_distance = mock.Mock(value=lambda: 0.3)
        self.filter_cluster_scope = mock.Mock(currentData=lambda: "current")
        self.status_bar = QProgressBar(self)
        self.active_cluster_id = "error_matches"
        self._refresh_left_panel = mock.Mock()
        self._render_gallery = mock.Mock()
        self.image_cache = self.image_loader = None
        self.root = root

    def _get_cluster_item_data_by_id(self, cluster_id):
        return self.target

    def _get_image_path(self, filename):
        return self.root / filename


class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        context = mock.Mock()
        context.get_structured.return_value = None
        patcher = mock.patch('run_cluster_editor.pysm_context', context)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_batch_checkbox_is_inside_thumbnail_for_different_sizes(self):
        widget = QListWidget()
        delegate = BatchFaceDelegate(widget)
        for size in (100, 150, 220):
            with self.subTest(size=size):
                widget.setIconSize(QSize(size, size))
                cell = QRect(10, 20, size + 20, size + 60)
                image = QRect(cell.x() + (cell.width() - size) // 2, cell.y() + 6, size, size)
                checkbox = delegate.checkbox_rect(cell)
                self.assertTrue(image.contains(checkbox))
                self.assertLess(checkbox.right(), image.right())
        widget.close()

    def test_batch_dialog_selects_best_per_photo_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = QtImageCache(root / 'cache', memory_limit_bytes=1_000_000)
            loader = AsyncImageLoader(cache, max_threads=1)
            first, second = root / 'a.jpg', root / 'b.jpg'
            img = QImage(100, 100, QImage.Format.Format_RGB32)
            img.fill(0)
            img.save(str(first)); img.save(str(second))
            faces = [Face([10, 10, 40, 40]), Face([40, 10, 70, 40]), Face([10, 10, 40, 40])]
            hits = [SimilarFace(FaceAddress('a.jpg', 0, 0), 0.1),
                    SimilarFace(FaceAddress('a.jpg', 1, 1), 0.2),
                    SimilarFace(FaceAddress('b.jpg', 0, 0), 0.3)]
            preview = mock.Mock()
            w = WindowHarness(root)
            dialog = SimilarFacesDialog([(hits[0], faces[0], first, (100, 100)),
                                         (hits[1], faces[1], first, (100, 100)),
                                         (hits[2], faces[2], second, (100, 100))],
                                        'Иванов Иван', w, image_cache=cache, image_loader=loader,
                                        preview_callback=preview, student_id="A7K3-S001")
            dialog.setStyleSheet('QCheckBox::indicator:checked { background: #b5227a; width: 16px; height: 16px; }')
            dialog.show()
            deadline = time.monotonic() + 5
            while dialog.channels and time.monotonic() < deadline:
                self.app.processEvents(); time.sleep(0.005)
            self.assertFalse(dialog.channels)
            self.assertEqual(dialog.selected_hits(), [hits[0], hits[2]])
            self.assertTrue(dialog.accept_button.isEnabled())
            self.assertEqual(dialog.student_label.text(), 'ИВАНОВ ИВАН')
            self.assertEqual(dialog.student_id_label.text(), 'A7K3-S001')
            labels = [label.text() for label in dialog.findChildren(QLabel)]
            self.assertIn('Все выбранные лица будут идентифицированы как Иванов Иван', labels)
            self.assertNotIn('На каждой фотографии можно выбрать только одно лицо.', labels)
            self.assertIs(dialog.student_label.parent(), dialog.student_card)
            self.assertIs(dialog.student_id_label.parent(), dialog.student_card)
            self.assertGreater(dialog.student_id_label.y(), dialog.student_label.y())
            self.assertEqual(dialog.student_id_label.x(), dialog.student_label.x())
            self.assertIn('3 лица', dialog.found_label.text())
            self.assertEqual(dialog.status.text(), 'Выбрано фотографий: 2')
            self.assertEqual(dialog.accept_button.property('class'), 'primary')
            self.app.processEvents()
            self.assertIs(dialog.status.parent(), dialog.found_label.parent())
            self.assertGreater(dialog.status.y(), dialog.found_label.y())
            self.assertEqual(dialog.status.geometry().right(), dialog.found_label.geometry().right())
            for label in (dialog.found_label, dialog.status):
                self.assertFalse(label.wordWrap())
                self.assertGreaterEqual(label.width(), label.fontMetrics().horizontalAdvance(label.text()))
            dialog.clear_selection()
            self.assertEqual(dialog.status.text(), 'Выбрано фотографий: 0')
            self.assertFalse(dialog.accept_button.isEnabled())
            item_rect = dialog.list_widget.visualItemRect(dialog.list_widget.item(0))
            checkbox_rect = dialog.list_widget.itemDelegate().checkbox_rect(item_rect)
            QTest.mouseClick(dialog.list_widget.viewport(), Qt.MouseButton.LeftButton,
                             pos=checkbox_rect.center())
            self.assertEqual(dialog.selected_hits(), [hits[0]])
            self.app.processEvents()
            rendered = dialog.list_widget.viewport().grab().toImage()
            self.assertEqual(rendered.pixelColor(checkbox_rect.left() + 3, checkbox_rect.top() + 3).name(), '#b5227a')
            dialog.setStyleSheet('QCheckBox::indicator:checked { background: #22aaee; width: 16px; height: 16px; }')
            self.app.processEvents()
            rendered = dialog.list_widget.viewport().grab().toImage()
            self.assertEqual(rendered.pixelColor(checkbox_rect.left() + 3, checkbox_rect.top() + 3).name(), '#22aaee')
            QTest.mouseClick(dialog.list_widget.viewport(), Qt.MouseButton.LeftButton,
                             pos=checkbox_rect.center())
            self.assertEqual(dialog.selected_hits(), [])
            dialog.list_widget.setCurrentRow(0)
            dialog.list_widget.setFocus()
            QTest.keyClick(dialog.list_widget, Qt.Key.Key_Space)
            self.assertEqual(dialog.selected_hits(), [hits[0]])
            dialog.clear_selection()
            dialog.select_all()
            self.assertEqual(dialog.selected_hits(), [hits[0], hits[2]])
            dialog.list_widget.item(1).setCheckState(Qt.CheckState.Checked)
            self.assertEqual(dialog.selected_hits(), [hits[1], hits[2]])
            dialog._preview(dialog.list_widget.item(1))
            preview.assert_called_once_with(hits[1])
            dialog.clear_selection()
            self.assertEqual(dialog.selected_hits(), [])
            dialog.reject(); loader.cancel_all(); loader.wait_for_done(5000); w.close()

    def test_batch_review_applies_selected_once_per_photo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            w = WindowHarness(root)
            first, alternate, second, untouched = [Face([0, 0, 5, 5]) for _ in range(4)]
            w.data_manager.records = {'a.jpg': record('a.jpg', [first, alternate]),
                                      'b.jpg': record('b.jpg', [second]),
                                      'c.jpg': record('c.jpg', [untouched])}
            for name in w.data_manager.records:
                (root / name).touch()
            hits = [SimilarFace(FaceAddress('a.jpg', 0, 0), 0.1),
                    SimilarFace(FaceAddress('a.jpg', 1, 1), 0.2),
                    SimilarFace(FaceAddress('b.jpg', 0, 0), 0.3),
                    SimilarFace(FaceAddress('c.jpg', 0, 0), 0.4)]
            controller = SimilarFacesController(w)
            controller.manager = w.data_manager
            controller.identities = {(name, i): face for name, r in w.data_manager.records.items()
                                     for i, face in enumerate(r.faces)}
            controller.target_id, controller.student_id, controller.target_name = '0', 'A7K3-S001', 'Иван'
            dialog = mock.Mock()
            # Защита остаётся и при некорректном результате диалога с двумя лицами одного фото.
            dialog.selected_hits.return_value = hits[:3]
            with mock.patch.object(QMessageBox, 'information'), \
                 mock.patch('_lib.similar_faces_controller.SimilarFacesDialog', return_value=dialog) as factory, \
                 mock.patch('_lib.similar_faces_controller.ImageViewer') as viewer:
                def accept_after_preview():
                    factory.call_args.kwargs['preview_callback'](hits[0])
                    return QDialog.DialogCode.Accepted

                dialog.exec.side_effect = accept_after_preview
                controller._review(hits, 0)
            self.assertIs(viewer.call_args.kwargs['allow_face_assignment'], False)
            self.assertEqual(first.student_id, 'A7K3-S001')
            self.assertIsNone(alternate.student_id)
            self.assertEqual(second.student_id, 'A7K3-S001')
            self.assertIsNone(untouched.student_id)
            w.close()

    def test_pinned_source_thumbnail_stays_visible_independently_of_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            w = WindowHarness(root)
            cache = QtImageCache(root / "cache", memory_limit_bytes=1_000_000)
            loader = AsyncImageLoader(cache, max_threads=1)
            try:
                path = root / "seed.jpg"
                image = QImage(100, 100, QImage.Format.Format_RGB32)
                image.fill(Qt.GlobalColor.red)
                self.assertTrue(image.save(str(path)))
                other_path = root / "other.jpg"
                image.fill(Qt.GlobalColor.blue)
                self.assertTrue(image.save(str(other_path)))
                hit = SimilarFace(FaceAddress(path.name, 0, 0), 0.0, is_source=True)
                candidate = SimilarFace(FaceAddress(other_path.name, 0, 0), 0.1)
                entries = [(hit, Face([10, 10, 50, 50]), path, (100, 100)),
                           (candidate, Face([10, 10, 50, 50]), other_path, (100, 100))]
                dialog = SimilarFacesDialog(entries, "Иван", w, image_cache=cache, image_loader=loader)
                dialog.list_widget.setMaximumHeight(145)
                dialog.show()
                try:
                    deadline = time.monotonic() + 5
                    while dialog.channels and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(0.005)
                    self.assertIn("Исходное лицо", dialog.list_widget.item(0).text())
                    self.assertIn("К проверке: 2 фото", dialog.found_label.text())
                    thumbnail = dialog.source_thumbnail
                    self.assertTrue(thumbnail.isVisible())
                    self.assertIs(thumbnail.parent(), dialog.student_card)
                    self.assertFalse(thumbnail.pixmap().isNull())
                    sample = thumbnail.pixmap().toImage().pixelColor(5, 5)
                    self.assertGreater(sample.red(), sample.blue())
                    self.assertLess(thumbnail.x(), dialog.student_label.x())
                    scroll = dialog.list_widget.verticalScrollBar()
                    self.assertGreater(scroll.maximum(), 0)
                    position = thumbnail.pos()
                    scroll.setValue(scroll.maximum())
                    self.assertEqual(thumbnail.pos(), position)
                    self.assertTrue(thumbnail.isVisible())
                    self.assertEqual(dialog.selected_hits(), [hit, candidate])
                    dialog.list_widget.item(0).setCheckState(Qt.CheckState.Unchecked)
                    self.assertEqual(dialog.selected_hits(), [candidate])
                    self.assertTrue(dialog.accept_button.isEnabled())
                    self.assertFalse(thumbnail.pixmap().isNull())
                    dialog.clear_selection()
                    self.assertFalse(dialog.accept_button.isEnabled())
                finally:
                    dialog.reject()
            finally:
                loader.cancel_all()
                loader.wait_for_done(5000)
                w.close()

    def test_pinned_assigned_source_is_not_added_to_review_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            w = WindowHarness(root)
            cache = QtImageCache(root / "cache", memory_limit_bytes=1_000_000)
            loader = AsyncImageLoader(cache, max_threads=1)
            source_path, other_path = root / "seed.jpg", root / "other.jpg"
            image = QImage(100, 100, QImage.Format.Format_RGB32)
            image.fill(Qt.GlobalColor.green)
            self.assertTrue(image.save(str(source_path)))
            image.fill(Qt.GlobalColor.blue)
            self.assertTrue(image.save(str(other_path)))
            candidate = SimilarFace(FaceAddress(other_path.name, 0, 0), 0.1)
            face = Face([10, 10, 50, 50])
            dialog = SimilarFacesDialog(
                [(candidate, face, other_path, (100, 100))], "Иван", w, image_cache=cache,
                image_loader=loader, source_preview=(face, source_path, (100, 100)),
            )
            try:
                deadline = time.monotonic() + 5
                while (dialog.channels or dialog._source_channel is not None) and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(0.005)
                thumbnail = dialog.source_thumbnail.pixmap()
                self.assertFalse(thumbnail.isNull())
                sample = thumbnail.toImage().pixelColor(5, 5)
                self.assertGreater(sample.green(), sample.blue())
                self.assertEqual(dialog.list_widget.count(), 1)
                self.assertEqual(dialog.selected_hits(), [candidate])
                self.assertIn("Найдено: 1 фото", dialog.found_label.text())
            finally:
                dialog.reject()
                loader.cancel_all()
                loader.wait_for_done(5000)
                w.close()

    def test_batch_dialog_does_not_select_candidate_without_thumbnail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = QtImageCache(root / 'cache', memory_limit_bytes=1_000_000)
            loader = AsyncImageLoader(cache, max_threads=1)
            photo = root / 'a.jpg'
            image = QImage(10, 10, QImage.Format.Format_RGB32)
            image.fill(0); image.save(str(photo))
            hit = SimilarFace(FaceAddress('a.jpg', 0, 0), 0.1)
            w = WindowHarness(root)
            dialog = SimilarFacesDialog([(hit, Face([0, 0, 0, 0]), photo, (10, 10))],
                                        'Иван', w, image_cache=cache, image_loader=loader)
            dialog.select_all()
            self.assertEqual(dialog.selected_hits(), [])
            self.assertFalse(dialog.accept_button.isEnabled())
            self.assertIn('Нет миниатюры', dialog.list_widget.item(0).text())
            dialog.reject(); loader.cancel_all(); loader.wait_for_done(5000); w.close()

    def test_manual_batch_skips_already_assigned_and_keeps_other_photos(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = WindowHarness(Path(tmp))
            w.mode = 'matches'
            w.similar_faces_controller = mock.Mock(busy=False)
            assigned = Face([0, 0, 1, 1], student_id='A7K3-S001',
                            extra_data={'matched_portrait_cluster_label': 0})
            blocked = Face([0, 0, 1, 1])
            allowed = Face([0, 0, 1, 1])
            w.data_manager.records = {'same.jpg': record('same.jpg', [assigned, blocked]),
                                      'other.jpg': record('other.jpg', [allowed])}
            with mock.patch.object(QMessageBox, 'information') as message:
                MainWindow._process_drop_logic(w, 'error_matches', '0', ['same.jpg', 'other.jpg'])
            self.assertIsNone(blocked.student_id)
            self.assertEqual(assigned.student_id, 'A7K3-S001')
            self.assertIsNone(allowed.student_id)
            self.assertIn('same.jpg', message.call_args.args[2])
            w.similar_faces_controller.start.assert_called_once_with('0', {'other.jpg': 0}, confirm_seeds=True)
            w._refresh_left_panel.assert_not_called()
            w.close()

    def test_similar_review_skips_photo_with_existing_assignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = WindowHarness(Path(tmp))
            unknown = Face([0, 0, 1, 1])
            known = Face([0, 0, 1, 1], student_id='A7K3-S001',
                         extra_data={'matched_portrait_cluster_label': 0})
            w.data_manager.records = {'photo.jpg': record('photo.jpg', [unknown, known])}
            (Path(tmp) / 'photo.jpg').touch()
            controller = SimilarFacesController(w)
            controller.manager = w.data_manager
            controller.identities = {('photo.jpg', 0): unknown}
            controller.target_id, controller.student_id, controller.target_name = '0', 'A7K3-S001', 'Иван'
            with mock.patch.object(QMessageBox, 'information'), \
                 mock.patch('_lib.similar_faces_controller.SimilarFacesDialog') as dialog:
                controller._review([SimilarFace(FaceAddress('photo.jpg', 0, 0), 0.0)], 0)
            dialog.assert_not_called()
            self.assertIsNone(unknown.student_id)
            self.assertEqual(known.student_id, 'A7K3-S001')
            w.close()

    def test_similar_review_rechecks_assignment_after_dialog(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = WindowHarness(Path(tmp))
            unknown, other = Face([0, 0, 1, 1]), Face([2, 0, 3, 1])
            w.data_manager.records = {'photo.jpg': record('photo.jpg', [unknown, other])}
            (Path(tmp) / 'photo.jpg').touch()
            controller = SimilarFacesController(w)
            controller.manager = w.data_manager
            controller.identities = {('photo.jpg', 0): unknown}
            controller.target_id, controller.student_id, controller.target_name = '0', 'A7K3-S001', 'Иван'
            dialog = mock.Mock()
            def assign_during_dialog():
                other.student_id = 'A7K3-S001'
                other.extra_data['matched_portrait_cluster_label'] = 0
                return QDialog.DialogCode.Accepted
            dialog.exec.side_effect = assign_during_dialog
            hit = SimilarFace(FaceAddress('photo.jpg', 0, 0), 0.0)
            dialog.selected_hits.return_value = [hit]
            with mock.patch.object(QMessageBox, 'information'), \
                 mock.patch('_lib.similar_faces_controller.SimilarFacesDialog', return_value=dialog):
                controller._review([hit], 0)
            self.assertIsNone(unknown.student_id)
            self.assertEqual(other.student_id, 'A7K3-S001')
            w.close()

    def test_matches_window_has_search_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            harness = WindowHarness(root)
            roster_path = harness.data_manager.student_roster.path
            harness.close()
            portrait = Face([0, 0, 5, 5], cluster_label=0, student_id="A7K3-S001")
            data = {"ref.jpg": record("ref.jpg", [portrait], portrait=True).to_dict()}
            (root / "info_faces.json").write_text(json.dumps(data), encoding="utf-8")
            window = MainWindow(root, None, "matches", 1, "", "", student_list_file=roster_path)
            window.resize(1920, 1000)
            window.show()
            deadline = time.monotonic() + 5
            while not window.data_manager.records and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.005)
            while window.data_load_thread is not None and window.data_load_thread.isRunning() and time.monotonic() < deadline:
                self.app.processEvents()
            self.assertTrue(window.data_manager.records)
            self.assertEqual(window.spin_similarity_distance.value(), 0.30)
            window.filter_tabs.setCurrentIndex(1)
            self.assertTrue(window.spin_similarity_distance.isVisible())
            window.spin_similarity_distance.setValue(0.15)
            self.assertEqual(window.spin_similarity_distance.value(), 0.15)
            if os.environ.get("CE_TEST_SCREENSHOT"):
                self.app.processEvents()
                window.grab().save(os.environ["CE_TEST_SCREENSHOT"])
            window.close()
            self.app.processEvents()

    def test_review_requires_confirmation_even_for_one_face(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = QtImageCache(Path(tmp) / "cache", memory_limit_bytes=1_000_000)
            loader = AsyncImageLoader(cache, max_threads=1)
            source = Path(tmp) / "test.jpg"
            image = QImage(10, 10, QImage.Format.Format_RGB32)
            image.fill(0)
            image.save(str(source))
            dialog = FaceSelectorDialog(source, [Face([0, 0, 5, 5])], image_cache=cache, image_loader=loader, review_distances=[0.1])
            self.assertEqual(dialog.get_selected_index(), -1)
            dialog.list_widget.clearSelection()
            dialog._on_accept()
            self.assertEqual(dialog.get_selected_index(), -1)
            self.assertFalse(dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok).isEnabled())
            dialog.done(FaceSelectorDialog.FINISH_REVIEW)
            self.assertEqual(dialog.result(), FaceSelectorDialog.FINISH_REVIEW)
            loader.cancel_all()
            loader.wait_for_done(5000)

    def test_background_search_filtering_confirmation_and_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            w = WindowHarness(root)
            manager = w.data_manager
            seed = Face([0, 0, 1, 1], student_id="A7K3-S001", extra_data={"matched_portrait_cluster_label": 0})
            unknown = Face([0, 0, 1, 1])
            known = Face([0, 0, 1, 1], student_id="A7K3-S001", extra_data={"matched_portrait_cluster_label": 0})
            trash = Face([0, 0, 1, 1], quality_status="trash")
            portrait = Face([0, 0, 1, 1], cluster_label=0, student_id="A7K3-S001")
            manager.records = {
                "seed.jpg": record("seed.jpg", [seed]),
                "photo.jpg": record("photo.jpg", [unknown, trash]),
                "already.jpg": record("already.jpg", [known]),
                "ref.jpg": record("ref.jpg", [portrait], portrait=True),
            }
            (root / "photo.jpg").touch()
            write_embeddings(manager.embeddings_dir, [[1, 0]] * 5, {"seed.jpg": [0], "photo.jpg": [1, 2], "already.jpg": [3], "ref.jpg": [4]})
            controller = SimilarFacesController(w)
            dialog = mock.Mock()
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.selected_hits.return_value = [SimilarFace(FaceAddress('photo.jpg', 0, 0), 0.0)]
            with mock.patch("_lib.similar_faces_controller.SimilarFacesDialog", return_value=dialog) as selector:
                with mock.patch.object(QMessageBox, "information"):
                    controller.start("0", {"seed.jpg": 0})
                    deadline = time.monotonic() + 5
                    while controller.busy and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(0.005)
                    self.assertFalse(controller.busy)
                self.assertEqual(selector.call_count, 1)
                self.assertEqual(selector.call_args.args[0][0][1], unknown)
                self.assertEqual(selector.call_args.args[1], "Иванов Иван")
                self.assertEqual(selector.call_args.kwargs["student_id"], "A7K3-S001")
                self.assertEqual(selector.call_args.kwargs["source_preview"], (seed, root / "seed.jpg", (100, 100)))
            self.assertEqual(unknown.student_id, "A7K3-S001")
            self.assertEqual(unknown.extra_data["matched_portrait_cluster_label"], 0)
            self.assertIsNone(trash.student_id)
            self.assertTrue(manager.save_data(), manager.last_error)
            saved = json.loads(manager.info_json_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["photo.jpg"]["faces"][0]["student_id"], "A7K3-S001")
            self.assertTrue((root / "matches_portrait_to_group.json").is_file())
            self.assertTrue((root / "error_matches.json").is_file())
            w.close()

    def test_skip_finish_and_stale_candidates_do_not_assign(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            w = WindowHarness(root)
            face = Face([0, 0, 1, 1])
            w.data_manager.records = {"photo.jpg": record("photo.jpg", [face])}
            (root / "photo.jpg").touch()
            controller = SimilarFacesController(w)
            controller.manager = w.data_manager
            controller.identities = {("photo.jpg", 0): face}
            controller.target_id = "0"
            controller.student_id = "A7K3-S001"
            controller.target_name = "Иван"
            address = FaceAddress("photo.jpg", 0, 0)
            hits = [SimilarFace(address, 0.0)]
            for outcome in (QDialog.DialogCode.Rejected, QDialog.DialogCode.Accepted):
                with mock.patch.object(QMessageBox, "information"):
                    with mock.patch("_lib.similar_faces_controller.SimilarFacesDialog") as factory:
                        factory.return_value.exec.return_value = outcome
                        factory.return_value.selected_hits.return_value = []
                        controller._review(hits, 0)
                self.assertIsNone(face.student_id)
            w.data_manager.records["photo.jpg"].faces[0] = Face([0, 0, 1, 1])
            self.assertIsNone(controller._current_face(address))
            controller.manager = mock.Mock()
            self.assertIsNone(controller._current_face(address))
            w.close()

    def test_context_assignment_only_shows_review_for_additional_faces(self):
        cases = ("accept_all", "omit_source", "cancel_review", "cancel_search", "no_hits",
                 "missing_photo", "missing_vectors", "target_changed")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                w = WindowHarness(root)
                source = Face([0, 0, 5, 5], face_index=1)
                source.extra_data["nearest_portrait_candidate"] = {
                    "cluster_label": 0, "student_id": "A7K3-S001", "distance": 0.1727,
                }
                same_photo = Face([6, 6, 9, 9], face_index=0)
                candidate = Face([0, 0, 5, 5])
                faces = {"seed.jpg": [source, same_photo], "other.jpg": [candidate]}
                w.data_manager.records = {name: record(name, items) for name, items in faces.items()}
                for image_record in w.data_manager.records.values():
                    image_record.commit_changes()
                for name in faces:
                    if case != "missing_photo" or name != "other.jpg":
                        (root / name).touch()
                if case != "missing_vectors":
                    candidate_vector = [0, 1] if case in ("no_hits", "target_changed") else [1, 0]
                    write_embeddings(w.data_manager.embeddings_dir, [[0, 1], [1, 0], candidate_vector],
                                     {"seed.jpg": [0, 1], "other.jpg": [2]})
                controller = SimilarFacesController(w)
                dialog = mock.Mock()
                shown = []

                def open_review(entries, *args, **kwargs):
                    shown.extend(entry[0] for entry in entries)
                    self.assertIsNone(source.student_id)
                    self.assertIsNone(candidate.student_id)
                    self.assertFalse(w.data_manager.has_changes())
                    dialog.selected_hits.return_value = [
                        hit for hit in shown if case != "omit_source" or not hit.is_source
                    ]
                    dialog.exec.return_value = (QDialog.DialogCode.Rejected if case == "cancel_review"
                                                else QDialog.DialogCode.Accepted)
                    return dialog

                with mock.patch("_lib.similar_faces_controller.SimilarFacesDialog", side_effect=open_review) as review, \
                        mock.patch.object(QMessageBox, "information") as information, \
                        mock.patch.object(QMessageBox, "warning") as warning:
                    controller.start("0", {"seed.jpg": 0}, confirm_seeds=True)
                    self.assertIsNone(source.student_id)
                    if case == "cancel_search":
                        controller.cancel_search()
                    if case == "target_changed":
                        w.target = {**w.target, "student_id": "A7K3-S002"}
                    deadline = time.monotonic() + 5
                    while controller.busy and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(0.005)
                    self.assertFalse(controller.busy)
                    information.assert_not_called()
                    warning.assert_not_called()
                    if case == "missing_vectors":
                        self.assertIn("эмбеддингов", w.status_bar.format())
                    self.assertEqual(review.call_count, int(case in ("accept_all", "omit_source", "cancel_review")))
                expected = ["seed.jpg", "other.jpg"] if case in ("accept_all", "omit_source", "cancel_review") else []
                self.assertEqual([hit.address.filename for hit in shown], expected)
                if shown:
                    self.assertTrue(shown[0].is_source)
                self.assertEqual(source.student_id, "A7K3-S001" if case in (
                    "accept_all", "no_hits", "missing_photo", "missing_vectors") else None)
                self.assertEqual(candidate.student_id, "A7K3-S001" if case in ("accept_all", "omit_source") else None)
                self.assertNotIn("match_distance", source.extra_data)
                self.assertNotIn("match_distance", candidate.extra_data)
                self.assertEqual(source.extra_data["nearest_portrait_candidate"]["distance"], 0.1727)
                self.assertIsNone(same_photo.student_id)
                self.assertFalse(w.data_manager.info_json_path.exists())
                w.close()

    def test_source_alone_is_assigned_without_search_or_dialog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            w = WindowHarness(root)
            source = Face([0, 0, 5, 5])
            w.data_manager.records = {"seed.jpg": record("seed.jpg", [source])}
            controller = SimilarFacesController(w)
            with mock.patch("_lib.similar_faces_controller.SimilarFacesWorker") as worker, \
                    mock.patch("_lib.similar_faces_controller.SimilarFacesDialog") as dialog, \
                    mock.patch.object(QMessageBox, "information") as information:
                controller.start("0", {"seed.jpg": 0}, confirm_seeds=True)
                worker.assert_not_called()
                dialog.assert_not_called()
                information.assert_not_called()
            self.assertEqual(source.student_id, "A7K3-S001")
            self.assertFalse(controller.busy)
            w._refresh_left_panel.assert_called_once_with()
            w.close()

    def test_new_cluster_is_created_only_for_faces_selected_after_search(self):
        cases = ("accept_all", "omit_source", "cancel_review", "cancel_search",
                 "empty_selection", "no_hits", "no_candidates")
        files = ("info_faces.json", "matches_portrait_to_group.json", "error_matches.json")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                w = WindowHarness(root)
                self.addCleanup(w.close)
                w._get_cluster_item_data_by_id = mock.Mock(
                    side_effect=AssertionError("До создания кластера искать его в виджете нельзя.")
                )
                manager = w.data_manager
                student, = manager.available_students()
                source = Face([0, 0, 9, 9])
                candidate = Face([1, 1, 10, 10])
                alternate = Face([20, 20, 32, 32])
                other = Face([0, 0, 10, 10])
                photos = {"source.jpg": [source]}
                if case != "no_candidates":
                    photos.update({"a.jpg": [candidate, alternate], "b.jpg": [other]})
                    similar_vector = [0, 1] if case == "no_hits" else [1, 0]
                    write_embeddings(manager.embeddings_dir, [[1, 0]] + [similar_vector] * 3,
                                     {"source.jpg": [0], "a.jpg": [1, 2], "b.jpg": [3]})
                manager.records = {name: record(name, faces) for name, faces in photos.items()}
                for name, image_record in manager.records.items():
                    image_record.image_type_override = "group"
                    (root / name).touch()
                self.assertTrue(manager.save_data(), manager.last_error)
                before = {name: (root / name).read_bytes() for name in files}

                def confirm(entries, target_name, *args, **kwargs):
                    self.assertEqual(target_name, student.display_name)
                    self.assertEqual(kwargs["student_id"], student.student_id)
                    self.assertEqual(list(manager.get_clusters()), [])
                    self.assertFalse(manager.has_changes())
                    self.assertEqual({name: (root / name).read_bytes() for name in files}, before)
                    hits = [entry[0] for entry in entries]
                    self.assertEqual([(hit.address.filename, hit.address.position) for hit in hits],
                                     [("source.jpg", 0), ("a.jpg", 0), ("a.jpg", 1), ("b.jpg", 0)])
                    self.assertTrue(hits[0].is_source)
                    selected = hits
                    if case == "omit_source":
                        selected = [hits[2]]
                    elif case == "empty_selection":
                        selected = []
                    outcome = (QDialog.DialogCode.Rejected if case == "cancel_review"
                               else QDialog.DialogCode.Accepted)
                    return mock.Mock(exec=mock.Mock(return_value=outcome),
                                     selected_hits=mock.Mock(return_value=selected))

                controller = SimilarFacesController(w)
                with mock.patch("_lib.similar_faces_controller.SimilarFacesDialog", side_effect=confirm) as review, \
                        mock.patch.object(QMessageBox, "warning") as warning, \
                        mock.patch.object(QMessageBox, "information") as information:
                    controller.start_new_cluster(student, "source.jpg", 0)
                    if case != "no_candidates":
                        self.assertIsNone(source.student_id)
                        self.assertFalse(manager.has_changes())
                    if case == "cancel_search":
                        controller.cancel_search()
                    deadline = time.monotonic() + 5
                    while controller.busy and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(0.005)
                    self.assertFalse(controller.busy)
                    self.assertEqual(review.call_count, int(case in (
                        "accept_all", "omit_source", "cancel_review", "empty_selection")))
                    warning.assert_not_called()
                    information.assert_not_called()

                self.assertEqual({name: (root / name).read_bytes() for name in files}, before)
                expected = {
                    "accept_all": {("source.jpg", 0), ("a.jpg", 0), ("b.jpg", 0)},
                    "omit_source": {("a.jpg", 1)},
                    "no_hits": {("source.jpg", 0)},
                    "no_candidates": {("source.jpg", 0)},
                }.get(case, set())
                self.assertEqual(manager.has_changes(), bool(expected))
                if not expected:
                    self.assertEqual(manager.get_clusters(), {})
                    w._refresh_left_panel.assert_not_called()
                    continue
                w._refresh_left_panel.assert_called_once_with()
                self.assertTrue(manager.save_data(), manager.last_error)
                main, matches, errors = [json.loads((root / name).read_text(encoding="utf-8")) for name in files]
                assigned = {(name, index) for name, image_record in main.items()
                            for index, face in enumerate(image_record["faces"])
                            if face.get("manual_person_cluster") and face.get("student_id") == student.student_id}
                self.assertEqual(assigned, expected)
                self.assertEqual(set(matches), {"0"})
                self.assertEqual(matches["0"]["student_id"], student.student_id)
                self.assertEqual({entry["filename"] for entry in matches["0"]["group_photos"]},
                                 {name for name, _ in expected})
                self.assertEqual({(entry["filename"], face["face_index"]) for entry in errors["unmatched_files"]
                                  for face in entry["faces"]},
                                 {(name, pos) for name, faces in photos.items()
                                  for pos in range(len(faces))} - expected)
                reloaded = ClusterDataManager(root, mode="matches", student_list_file=manager.student_roster.path)
                self.assertEqual(reloaded.load_data(), (True, ""))
                self.assertEqual(set(reloaded.get_clusters()), {"0"})
                self.assertEqual(set(reloaded.get_files_for_cluster({}, "0")), {name for name, _ in expected})
                self.assertFalse(reloaded.has_changes())

    def test_manual_batch_uses_only_selected_faces_as_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = WindowHarness(Path(tmp))
            w.mode = "matches"
            w.similar_faces_controller = mock.Mock(busy=False)
            known = Face([0, 0, 1, 1], extra_data={"matched_portrait_cluster_label": 3})
            first, selected, automatic, skipped = [Face([0, 0, 1, 1]) for _ in range(4)]
            w.data_manager.records = {
                "a.jpg": record("a.jpg", [known, first, selected]),
                "b.jpg": record("b.jpg", [automatic]),
                "c.jpg": record("c.jpg", [skipped, Face([0, 0, 1, 1])]),
            }
            accepted = mock.Mock()
            accepted.exec.return_value = QDialog.DialogCode.Accepted
            accepted.get_selected_index.return_value = 1
            rejected = mock.Mock()
            rejected.exec.return_value = QDialog.DialogCode.Rejected
            with mock.patch("run_cluster_editor.FaceSelectorDialog", side_effect=[accepted, rejected]):
                MainWindow._process_drop_logic(w, "error_matches", "0", ["a.jpg", "b.jpg", "c.jpg"])
            w.similar_faces_controller.start.assert_not_called()
            w._refresh_left_panel.assert_not_called()
            with mock.patch("run_cluster_editor.FaceSelectorDialog", return_value=accepted):
                MainWindow._process_drop_logic(w, "error_matches", "0", ["a.jpg", "b.jpg"])
            w.similar_faces_controller.start.assert_called_once_with(
                "0", {"a.jpg": 2, "b.jpg": 0}, confirm_seeds=True,
            )
            self.assertIsNone(selected.student_id)
            self.assertIsNone(automatic.student_id)
            self.assertIsNone(first.student_id)
            self.assertIsNone(skipped.student_id)
            self.assertEqual(known.extra_data["matched_portrait_cluster_label"], 3)
            w.close()

    def test_matches_drop_submits_a_request_without_moving_qt_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = WindowHarness(Path(tmp))
            self.addCleanup(w.close)
            w.mode = "matches"
            gallery = ImageDragListWidget(w)
            item = QListWidgetItem(gallery)
            item.setData(Qt.ItemDataRole.UserRole, {"filename": "source.jpg"})
            pixmap = QPixmap(32, 32)
            pixmap.fill(Qt.GlobalColor.black)
            item.setData(Qt.ItemDataRole.DecorationRole, pixmap)
            gallery.setCurrentItem(item)
            target = ClusterDropListWidget(w)
            cluster = QListWidgetItem("Целевой кластер", target)
            cluster.setData(Qt.ItemDataRole.UserRole, {"id": "0"})
            w.show()
            self.app.processEvents()
            with mock.patch("_lib.editor_widgets.QDrag") as drag:
                gallery.startDrag(Qt.DropAction.MoveAction | Qt.DropAction.CopyAction)
            drag.return_value.exec.assert_called_once_with(Qt.DropAction.CopyAction)
            mime, = drag.return_value.setMimeData.call_args.args
            self.assertIsInstance(mime, QMimeData)
            self.assertEqual(mime.text(), "error_matches::source.jpg")

            w._process_drop_logic = mock.Mock()
            target.itemsDropped.connect(lambda *args: MainWindow._handle_drop(w, *args))
            position = QPointF(target.visualItemRect(cluster).center())
            move_only = QDropEvent(position, Qt.DropAction.MoveAction, mime,
                                   Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            target.dropEvent(move_only)
            self.assertFalse(move_only.isAccepted())
            dropped = QDropEvent(position, Qt.DropAction.MoveAction | Qt.DropAction.CopyAction, mime,
                                 Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            target.dropEvent(dropped)
            self.assertTrue(dropped.isAccepted())
            self.assertEqual(dropped.dropAction(), Qt.DropAction.CopyAction)
            self.assertEqual(gallery.count(), 1)
            self.assertIs(gallery.item(0), item)
            self.assertEqual(target.count(), 1)
            w._process_drop_logic.assert_not_called()
            deadline = time.monotonic() + 2
            while not w._process_drop_logic.called and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.005)
            w._process_drop_logic.assert_called_once_with("error_matches", "0", ["source.jpg"])
            self.assertIs(gallery.item(0), item)

    def test_drop_batch_applies_only_after_search_and_confirmation(self):
        cases = ("no_candidates", "no_hits", "cancel_search", "cancel_review", "candidate_only", "assign_all")
        outputs = ("info_faces.json", "matches_portrait_to_group.json", "error_matches.json")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                w = WindowHarness(root)
                self.addCleanup(w.close)
                w.mode = "matches"
                manager = w.data_manager
                w.similar_faces_controller = SimilarFacesController(w)
                first, second, candidate = [Face([0, 0, 5, 5]) for _ in range(3)]
                photos = {"a.jpg": first, "b.jpg": second}
                if case != "no_candidates":
                    photos["c.jpg"] = candidate
                manager.records = {name: record(name, [face]) for name, face in photos.items()}
                for name, image_record in manager.records.items():
                    image_record.image_type_override = "group"
                    image_record.commit_changes()
                    (root / name).touch()
                manager.records["ref.jpg"] = record(
                    "ref.jpg", [Face([0, 0, 5, 5], cluster_label=0, student_id=w.target["student_id"])],
                    portrait=True,
                )
                if case != "no_candidates":
                    vectors = [[1, 0], [1, 0], [0, 1] if case == "no_hits" else [1, 0]]
                    write_embeddings(manager.embeddings_dir, vectors, {name: [i] for i, name in enumerate(photos)})
                self.assertTrue(manager.save_data(), manager.last_error)
                before = {name: (root / name).read_bytes() for name in outputs}
                target_before = manager.get_files_for_cluster({}, "0")
                gallery_before = manager.get_files_for_cluster({}, "error_matches")

                def confirm(entries, *args, **kwargs):
                    self.assertFalse(manager.has_changes())
                    self.assertEqual({name: (root / name).read_bytes() for name in outputs}, before)
                    self.assertEqual(manager.get_files_for_cluster({}, "0"), target_before)
                    self.assertEqual(manager.get_files_for_cluster({}, "error_matches"), gallery_before)
                    w._refresh_left_panel.assert_not_called()
                    hits = [entry[0] for entry in entries]
                    self.assertEqual([hit.address.filename for hit in hits], list(photos))
                    self.assertEqual([hit.is_source for hit in hits], [True, True, False])
                    selected = hits[-1:] if case == "candidate_only" else hits
                    outcome = (QDialog.DialogCode.Rejected if case == "cancel_review"
                               else QDialog.DialogCode.Accepted)
                    return mock.Mock(exec=mock.Mock(return_value=outcome),
                                     selected_hits=mock.Mock(return_value=selected))

                with mock.patch("_lib.similar_faces_controller.SimilarFacesDialog", side_effect=confirm) as review, \
                        mock.patch.object(QMessageBox, "warning") as warning:
                    MainWindow._process_drop_logic(w, "error_matches", "0", ["a.jpg", "b.jpg"])
                    if case != "no_candidates":
                        self.assertFalse(manager.has_changes())
                        w._refresh_left_panel.assert_not_called()
                    if case == "cancel_search":
                        w.similar_faces_controller.cancel_search()
                    deadline = time.monotonic() + 5
                    while w.similar_faces_controller.busy and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(0.005)
                    self.assertFalse(w.similar_faces_controller.busy)
                    warning.assert_not_called()
                    self.assertEqual(review.call_count, int(case in ("assign_all", "cancel_review", "candidate_only")))
                expected = {"no_candidates": ["a.jpg", "b.jpg"], "no_hits": ["a.jpg", "b.jpg"], "candidate_only": ["c.jpg"],
                            "assign_all": list(photos)}.get(case, [])
                unmatched = [name for name in photos if name not in expected]
                self.assertEqual(manager.get_files_for_cluster({}, "0"), expected)
                self.assertEqual(manager.get_files_for_cluster({}, "error_matches"), unmatched)
                self.assertEqual(w._refresh_left_panel.call_count, int(bool(expected)))
                self.assertEqual({name: (root / name).read_bytes() for name in outputs}, before)
                if expected:
                    self.assertTrue(manager.save_data(), manager.last_error)
                    main, matches, errors = [json.loads((root / name).read_text(encoding="utf-8")) for name in outputs]
                    self.assertEqual([name for name in photos if main[name]["faces"][0]["student_id"]], expected)
                    self.assertEqual([item["filename"] for item in matches["0"]["group_photos"]], expected)
                    self.assertEqual([item["filename"] for item in errors["unmatched_files"]], unmatched)
                    reloaded = ClusterDataManager(root, mode="matches", student_list_file=manager.student_roster.path)
                    self.assertEqual(reloaded.load_data(), (True, ""))
                    self.assertEqual(reloaded.get_files_for_cluster({}, "0"), expected)

    def test_cancel_or_missing_embeddings_preserves_original_assignment(self):
        for cancel_search in (True, False):
            with self.subTest(cancel=cancel_search), tempfile.TemporaryDirectory() as tmp:
                w = WindowHarness(Path(tmp))
                source = Face([0, 0, 1, 1], student_id="A7K3-S001", extra_data={"matched_portrait_cluster_label": 0})
                unknown = Face([0, 0, 1, 1])
                w.data_manager.records = {"seed.jpg": record("seed.jpg", [source]), "other.jpg": record("other.jpg", [unknown])}
                controller = SimilarFacesController(w)
                with mock.patch.object(QMessageBox, "warning") as warning, mock.patch("_lib.similar_faces_controller.SimilarFacesDialog") as question:
                    controller.start("0", {"seed.jpg": 0})
                    if cancel_search:
                        controller.cancel_search()
                    deadline = time.monotonic() + 5
                    while controller.busy and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(0.005)
                    self.assertFalse(controller.busy)
                    question.assert_not_called()
                    self.assertEqual(warning.call_count, 0 if cancel_search else 1)
                self.assertEqual(source.student_id, "A7K3-S001")
                self.assertIsNone(unknown.student_id)
                self.assertTrue(w.data_manager.has_changes())
                self.assertFalse(w.data_manager.info_json_path.exists())
                w.close()


if __name__ == "__main__":
    unittest.main()
