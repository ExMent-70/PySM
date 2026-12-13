"""Проверки назначения выбранного лица через контекстные меню."""
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QEvent, QObject, QPointF, QRect, Signal, Qt
from PySide6.QtGui import QColor, QFontMetrics, QImage, QMouseEvent, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QFrame, QLabel, QListWidget, QListWidgetItem,
    QStyleOptionViewItem, QWidget,
)

from _lib.data_models import Face, ImageRecord
from _lib.editor_delegates import ClusterItemDelegate, TEXT_COUNT_HEIGHT
from _lib.editor_dialogs import CREATE_CLUSTER_RESULT, ClusterSelectionDialog, StudentSelectionDialog
from _lib.editor_menus import EditorMenuManager
from _lib.editor_viewer import ImageViewer
from _lib.student_roster import StudentRecord
from pysm_lib.pysm_image_cache import AsyncImageLoader, QtImageCache
from run_cluster_editor import MainWindow


class FakeLoader(QObject):
    imageReady = Signal(object)

    def cancel(self, channel):
        pass


class ContextAssignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.context = Mock()
        self.context.get_structured.return_value = None
        patcher = patch('_lib.editor_dialogs.pysm_context', self.context)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_student_selection_shows_full_shoot_positions_for_current_session(self):
        window = QWidget()
        window.photo_session = "STREET"
        self.addCleanup(window.close)
        students = (
            StudentRecord("A7K3-S002", "Петров", "Пётр"),
            StudentRecord("A7K3-S004", "Соколов", "Иван"),
        )
        saved_orders = {
            "wf_student_ids_order.STREET_ids_order": ["A7K3-S001", "A7K3-S003", "a7k3-s002"],
            "wf_student_ids_order.SCHOOL_ids_order": ["A7K3-S004", "A7K3-S002"],
        }
        self.context.get_structured.side_effect = saved_orders.get
        dialog = StudentSelectionDialog(students, "A7K3-S004", window)
        self.context.get_structured.assert_called_once_with("wf_student_ids_order.STREET_ids_order")
        self.assertEqual(dialog.student_list.item(0).text(), "№ 03 — Петров Пётр [A7K3-S002]")
        self.assertEqual(dialog.student_list.currentItem().text(), "Соколов Иван [A7K3-S004]")
        dialog.search.setText("S002")
        self.assertEqual(dialog.student_list.count(), 1)
        self.assertEqual(dialog.student_list.currentItem().text(), "№ 03 — Петров Пётр [A7K3-S002]")
        dialog._accept_selection()
        self.assertEqual(dialog.selected_student_id(), "A7K3-S002")

        window.photo_session = "SCHOOL"
        dialog = StudentSelectionDialog(students, parent=window)
        self.context.get_structured.assert_called_with("wf_student_ids_order.SCHOOL_ids_order")
        self.assertEqual(dialog.student_list.item(0).text(), "№ 02 — Петров Пётр [A7K3-S002]")
        self.assertEqual(dialog.student_list.item(1).text(), "№ 01 — Соколов Иван [A7K3-S004]")
        dialog.reject()

    def test_invalid_or_missing_shoot_order_does_not_block_student_selection(self):
        window = QWidget()
        window.photo_session = "STREET"
        self.addCleanup(window.close)
        student = StudentRecord("A7K3-S001", "Иванов", "Иван")

        dialog = StudentSelectionDialog([student], parent=window)
        self.assertEqual(dialog.student_list.item(0).text(), student.display_label)
        dialog.reject()

        self.context.get_structured.return_value = ["A7K3-S001", "A7K3-S001"]
        with self.assertLogs("_lib.editor_dialogs", level="WARNING"):
            dialog = StudentSelectionDialog([student], parent=window)
        self.assertEqual(dialog.student_list.item(0).text(), student.display_label)
        dialog._accept_selection()
        self.assertEqual(dialog.selected_student_id(), student.student_id)

    def test_cluster_icon_size_restored_resized_and_saved(self):
        window = QWidget()
        window.cluster_list_widget = QListWidget(window)
        item = QListWidgetItem()
        name = '03-Гимальдинова Валерия [4KNV-S013]'
        item.setData(Qt.ItemDataRole.UserRole, {
            'id': '3', 'name': name, 'student_id': '4KNV-S013', 'is_changed': True,
        })
        window.cluster_list_widget.addItem(item)
        window.image_loader = FakeLoader(window)
        window.data_manager = SimpleNamespace(get_clusters=lambda: {})
        self.context.get_structured.return_value = 220
        dialog = ClusterSelectionDialog(window)
        self.assertEqual(dialog.size_slider.value(), 220)
        self.assertEqual(dialog.cluster_delegate.preview_size, 220)
        self.assertFalse(dialog.cluster_delegate.show_count)
        self.assertTrue(ClusterItemDelegate(window).show_count)
        without_count = dialog.cluster_delegate.sizeHint(None, None).height()
        dialog.cluster_delegate.show_count = True
        self.assertEqual(dialog.cluster_delegate.sizeHint(None, None).height(), without_count + TEXT_COUNT_HEIGHT)
        dialog.cluster_delegate.show_count = False
        self.assertEqual(dialog.size_slider.minimum(), 32)
        self.assertIn('background: transparent', dialog.size_slider.styleSheet())
        dialog.list_widget.setCurrentRow(0)
        shown_data = dialog.list_widget.item(0).data(Qt.ItemDataRole.UserRole)
        self.assertEqual(shown_data['display_name'], '03-Гимальдинова\nВалерия')
        self.assertTrue(dialog.cluster_delegate.two_line_name)
        self.assertEqual(shown_data['name'], name)
        dialog._filter('4knv-s013')
        self.assertFalse(dialog.list_widget.item(0).isHidden())
        original_height = dialog.list_widget.gridSize().height()
        dialog.size_slider.setValue(130)
        self.assertEqual(dialog.cluster_delegate.preview_size, 130)
        self.assertLess(dialog.list_widget.gridSize().height(), original_height)
        self.assertEqual(dialog.selected_cluster()['id'], '3')
        dialog.size_slider.setValue(86)
        self.assertEqual(dialog.cluster_delegate._content_width(), 100)
        grid = dialog.list_widget.gridSize()
        self.assertEqual(grid.width(), 116)
        # Paint two immediately adjacent cards to check the actual gap, not QListWidget.spacing().
        width = grid.width()
        canvas = QImage(2 * width, grid.height(), QImage.Format.Format_ARGB32)
        canvas.fill(Qt.GlobalColor.transparent)
        option = QStyleOptionViewItem()
        index = dialog.list_widget.model().index(0, 0)
        with QPainter(canvas) as painter:
            for left in (0, width):
                option.rect = QRect(left, 0, width, grid.height())
                dialog.cluster_delegate.paint(painter, option, index)
        for x in range(width - 3, width + 3):
            self.assertEqual(canvas.pixelColor(x, 1).alpha(), 0)
        for x in (width - 4, width + 3):
            self.assertEqual(canvas.pixelColor(x, 1), dialog.cluster_delegate.changed_indicator_color)
        dialog.size_slider.setValue(32)
        font = dialog.list_widget.font()
        self.assertEqual(dialog.cluster_delegate.title_font_size, 10)
        font.setPointSize(dialog.cluster_delegate.title_font_size)
        required = 2 * QFontMetrics(font).lineSpacing()
        self.assertGreaterEqual(dialog.cluster_delegate._name_height(), required)
        dialog.reject()
        self.context.get_structured.assert_called_with('sys_script_settings.claster_editor.icon_size')
        self.context.set_structured.assert_called_with('sys_script_settings.claster_editor.icon_size', 32)
        self.context.get_structured.return_value = 32
        reopened = ClusterSelectionDialog(window)
        self.assertEqual(reopened.size_slider.value(), 32)
        reopened.reject()
        window.close()

    def test_create_button_uses_danger_and_a_separate_dialog_result(self):
        window = QWidget()
        self.addCleanup(window.close)
        window.cluster_list_widget = QListWidget(window)
        window.image_loader = FakeLoader(window)
        window.data_manager = SimpleNamespace(get_clusters=lambda: {})
        dialog = ClusterSelectionDialog(window)
        self.assertEqual(dialog.create_cluster_button.property('class'), 'danger')
        self.assertTrue(dialog.create_cluster_button.isEnabled())
        self.assertIsNone(dialog.selected_cluster())
        accepted = Mock()
        dialog.accepted.connect(accepted)
        dialog.create_cluster_button.click()
        self.assertEqual(dialog.result(), CREATE_CLUSTER_RESULT)
        accepted.assert_not_called()

    def test_invalid_saved_icon_size_uses_default(self):
        for bad in (None, -1, 100000, '200', True):
            with self.subTest(value=bad):
                window = QWidget()
                window.cluster_list_widget = QListWidget(window)
                window.image_loader = FakeLoader(window)
                window.data_manager = SimpleNamespace(get_clusters=lambda: {})
                self.context.get_structured.return_value = bad
                dialog = ClusterSelectionDialog(window)
                self.assertEqual(dialog.size_slider.value(), dialog.ICON_SIZE_DEFAULT)
                dialog.reject()
                window.close()

    def test_viewer_hit_test_uses_photo_coordinates_and_visible_faces(self):
        record = ImageRecord('a.jpg', [Face([10, 10, 80, 80]), Face([30, 30, 50, 50])],
                             (100, 100), image_type='group', face_count=2)
        viewer = SimpleNamespace(draw_boxes=True, filenames=['a.jpg'], current_index=0,
                                 target_face_index=None, data_manager=SimpleNamespace(records={'a.jpg': record}))
        self.assertEqual(ImageViewer._face_index_at(viewer, QPointF(35, 35)), 1)
        viewer.target_face_index = 0
        self.assertEqual(ImageViewer._face_index_at(viewer, QPointF(35, 35)), 0)
        self.assertIsNone(ImageViewer._face_index_at(viewer, QPointF(90, 90)))
        viewer.draw_boxes = False
        self.assertIsNone(ImageViewer._face_index_at(viewer, QPointF(35, 35)))

    def test_viewer_assignment_menu_is_hidden_only_in_review_preview(self):
        face = Face([10, 10, 80, 80])
        record = ImageRecord('a.jpg', [face], (100, 100), image_type='group', face_count=1)
        manager = SimpleNamespace(records={'a.jpg': record})
        window = SimpleNamespace(mode='matches', data_manager=manager, menu_manager=Mock())
        viewer = SimpleNamespace(
            allow_face_assignment=False, parent=lambda: window, data_manager=manager,
            _face_index_at=lambda _point: 0, view=Mock(), filenames=['a.jpg'], current_index=0,
        )
        with patch('_lib.editor_viewer.QMenu') as menu:
            self.assertFalse(ImageViewer._show_face_context_menu(viewer, Mock()))
            menu.assert_not_called()
            viewer.allow_face_assignment = True
            self.assertTrue(ImageViewer._show_face_context_menu(viewer, Mock()))
            menu.return_value.addAction.assert_called_once_with('Идентифицировать лицо…')

    def test_viewer_unassign_menu_passes_the_face_under_the_pointer(self):
        faces = [Face([10, 10, 30, 30]), Face([40, 40, 80, 80])]
        faces[1].extra_data['matched_portrait_cluster_label'] = 0
        record = ImageRecord('a.jpg', faces, (100, 100), image_type='group')
        manager = SimpleNamespace(records={'a.jpg': record})
        window = SimpleNamespace(mode='matches', data_manager=manager, menu_manager=Mock())
        viewer = SimpleNamespace(
            allow_face_assignment=True, parent=lambda: window, data_manager=manager,
            _face_index_at=lambda _point: 1, view=Mock(), filenames=['a.jpg'], current_index=0,
        )
        with patch('_lib.editor_viewer.QMenu') as menu:
            self.assertTrue(ImageViewer._show_face_context_menu(viewer, Mock()))
            menu.return_value.addAction.assert_called_once_with('Отменить идентификацию лица')
            callback, = menu.return_value.addAction.return_value.triggered.connect.call_args.args
            callback()
        window.menu_manager.unassign_face_from_cluster.assert_called_once_with('a.jpg', 1, faces[1], parent=viewer)

    def test_face_panel_unassign_menu_uses_clicked_thumbnail(self):
        window = QWidget()
        self.addCleanup(window.close)
        window.mode = 'matches'
        window.image_list_widget = QListWidget(window)
        photo = QListWidgetItem(window.image_list_widget)
        photo.setData(Qt.ItemDataRole.UserRole, {'filename': 'a.jpg'})
        window.image_list_widget.setCurrentItem(photo)
        face_item = QListWidgetItem()
        face_item.setData(Qt.ItemDataRole.UserRole, 1)
        window.face_details_widget = Mock()
        window.face_details_widget.itemAt.return_value = face_item
        faces = [Face([10, 10, 30, 30]), Face([40, 40, 80, 80])]
        faces[1].extra_data['matched_portrait_cluster_label'] = 0
        window.data_manager = SimpleNamespace(records={
            'a.jpg': ImageRecord('a.jpg', faces, (100, 100), image_type='group'),
        })
        manager = EditorMenuManager(window)
        manager.unassign_face_from_cluster = Mock()
        open_action, unassign_action = Mock(), Mock()
        with patch('_lib.editor_menus.QMenu') as menu:
            menu.return_value.addAction.side_effect = [open_action, unassign_action]
            manager.show_face_details_context_menu(Mock())
            menu.return_value.addAction.assert_any_call('Отменить идентификацию лица')
            callback, = unassign_action.triggered.connect.call_args.args
            callback()
        manager.unassign_face_from_cluster.assert_called_once_with('a.jpg', 1, faces[1])

    def test_dialog_includes_hidden_clusters_and_filters_by_name(self):
        window = QWidget()
        window.cluster_list_widget = QListWidget(window)
        for cid, name in [('error_matches', 'Неопознанные'), ('2', 'Иванов Иван'), ('3', 'Петрова Анна')]:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, {'id': cid, 'name': name, 'student_id': cid if cid.isdigit() else None})
            window.cluster_list_widget.addItem(item)
            if cid == '3':
                item.setHidden(True)
        window.image_loader = FakeLoader(window)
        window.data_manager = SimpleNamespace(get_clusters=lambda: {})
        dialog = ClusterSelectionDialog(window)
        self.assertIsNotNone(dialog.findChild(QFrame, 'clusterSelectionHeader'))
        buttons = dialog.findChild(QDialogButtonBox)
        self.assertEqual(buttons.button(QDialogButtonBox.Ok).property('class'), 'primary')
        self.assertFalse(buttons.button(QDialogButtonBox.Ok).isEnabled())
        self.assertEqual(dialog.list_widget.count(), 2)
        dialog._filter('петрова')
        self.assertTrue(dialog.list_widget.item(0).isHidden())
        self.assertFalse(dialog.list_widget.item(1).isHidden())
        dialog.list_widget.setCurrentRow(1)
        self.assertEqual(dialog.selected_cluster()['id'], '3')
        dialog.reject()
        window.close()

    def test_cluster_dialog_requests_face_crops_for_both_cluster_types(self):
        window = QWidget()
        window.cluster_list_widget = QListWidget(window)
        clusters = {}
        for cid, filename, bbox, manual in [
            ('2', 'portrait.jpg', [10, 20, 40, 60], False),
            ('3', 'group.jpg', [50, 40, 90, 90], True),
            ('4', 'missing.jpg', [], False),
        ]:
            face = Face(bbox, student_id=cid, extra_data={'manual_person_cluster': manual})
            face.filename = filename
            clusters[cid] = [face]
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, {'id': cid, 'name': cid, 'student_id': cid,
                                                    'pixmap': QPixmap(4, 4)})
            window.cluster_list_widget.addItem(item)
        window.image_loader = FakeLoader(window)
        window.image_loader.request = Mock()
        window.data_manager = SimpleNamespace(get_clusters=lambda: clusters)
        window._get_image_path = lambda filename: Path(filename)
        tasks = []
        def make_request(task):
            tasks.append(task)
            return object(), None
        window._gallery_request_for_task = make_request
        dialog = ClusterSelectionDialog(window)
        self.assertEqual([task['bbox'] for task in tasks], [[10, 20, 40, 60], [50, 40, 90, 90]])
        self.assertTrue(all(task['variant'] == 'cluster_editor.cluster_selection_face.v1' for task in tasks))
        self.assertEqual(window.image_loader.request.call_count, 2)
        for row in range(3):
            self.assertTrue(dialog.list_widget.item(row).data(Qt.ItemDataRole.UserRole)['pixmap'].isNull())
            self.assertFalse(window.cluster_list_widget.item(row).data(Qt.ItemDataRole.UserRole)['pixmap'].isNull())
        dialog.reject()
        window.close()

    def test_cluster_dialog_loads_actual_cropped_faces(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'photo.png'
            photo = QImage(200, 100, QImage.Format.Format_RGB32)
            photo.fill(QColor('black'))
            painter = QPainter(photo)
            painter.fillRect(20, 20, 40, 40, QColor('red'))
            painter.fillRect(72, 20, 40, 40, QColor('blue'))
            painter.fillRect(120, 20, 40, 40, QColor('green'))
            painter.end()
            self.assertTrue(photo.save(str(path)))
            window = QWidget()
            window.cluster_list_widget = QListWidget(window)
            window.working_images_dir = root
            window.image_cache = QtImageCache(root / 'cache', memory_limit_bytes=1_000_000)
            window.image_loader = AsyncImageLoader(window.image_cache, max_threads=2)
            window._get_image_path = lambda _filename: path
            window._gallery_request_for_task = lambda task: MainWindow._gallery_request_for_task(window, task)
            clusters = {}
            for cid, bbox, manual in [('2', [20, 20, 60, 60], False),
                                      ('3', [120, 20, 160, 60], True)]:
                face = Face(bbox, student_id=cid, extra_data={'manual_person_cluster': manual})
                face.filename = path.name
                clusters[cid] = [face]
                item = QListWidgetItem()
                name = 'Иванов Иван' if cid == '2' else 'Петров Пётр'
                item.setData(Qt.ItemDataRole.UserRole, {
                    'id': cid, 'name': f'{cid}-{name} [{cid}]', 'student_id': cid,
                })
                window.cluster_list_widget.addItem(item)
            window.data_manager = SimpleNamespace(get_clusters=lambda: clusters)
            source_face = (path.name, (72, 20, 112, 60))
            dialog = ClusterSelectionDialog(
                window, source_face=source_face,
                candidate={'cluster_label': 2, 'student_id': '2', 'distance': 0.4832},
            )
            deadline = time.monotonic() + 5
            while dialog._channels and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.005)
            self.assertFalse(dialog._channels)
            for row, color in [(0, QColor('red')), (1, QColor('green'))]:
                image = dialog.list_widget.item(row).data(Qt.ItemDataRole.UserRole)['pixmap'].toImage()
                self.assertFalse(image.isNull())
                self.assertEqual(image.pixelColor(image.width() // 2, image.height() // 2), color)
            header = dialog.findChild(QFrame, 'clusterSelectionHeader')
            self.assertEqual(dialog.windowTitle(), 'Выбор кластера')
            instructions = header.layout().itemAt(0).layout()
            title = instructions.itemAt(0).widget()
            create_hint = instructions.itemAt(1).widget()
            self.assertEqual(title.text(), 'Выберите кластер для этого лица.')
            self.assertEqual(create_hint.text(), 'Если похожий кластер не существует - создайте новый кластер')
            self.assertTrue(create_hint.wordWrap())
            source_frame = dialog.findChild(QFrame, 'clusterSelectionSourceFace')
            self.assertIs(header.layout().itemAt(1).widget(), source_frame)
            self.assertIs(header.layout().itemAt(2).widget(), dialog.candidate_button)
            dialog.resize(720, 600)
            dialog.show()
            self.app.processEvents()
            self.assertGreater(create_hint.y(), title.y())
            self.assertGreaterEqual(create_hint.height(), create_hint.heightForWidth(create_hint.width()))
            self.assertEqual(source_frame.layout().itemAt(1).widget().text(), 'Неопознанное лицо')
            palette = dialog.create_cluster_button.palette()
            danger_color = palette.color(QPalette.ColorRole.Button).name()
            text_color = palette.color(QPalette.ColorRole.ButtonText).name()
            self.assertIn(f'background-color: {danger_color};', source_frame.styleSheet())
            self.assertIn(f'border: 1px solid {danger_color};', source_frame.styleSheet())
            self.assertIn(f'color: {text_color}; background: transparent;', source_frame.styleSheet())
            source = source_frame.layout().itemAt(0).widget().pixmap().toImage()
            self.assertFalse(source.isNull())
            self.assertEqual(source.pixelColor(source.width() // 2, source.height() // 2), QColor('blue'))
            footer = dialog.layout().itemAt(dialog.layout().count() - 1).layout()
            slider_position = footer.indexOf(dialog.size_slider)
            self.assertGreater(slider_position, footer.indexOf(dialog.create_cluster_button))
            self.assertIs(footer.itemAt(slider_position + 1).widget(), dialog.size_label)
            self.assertIs(footer.itemAt(slider_position + 2).widget(), dialog.findChild(QDialogButtonBox))

            labels = {label.text(): label for label in dialog.candidate_button.findChildren(QLabel)}
            self.assertFalse(labels['Ближайший эталон ·'].font().bold())
            self.assertTrue(labels['0.4832'].font().bold())
            self.assertTrue(labels['Иванов Иван'].font().bold())
            self.assertTrue(all(
                label.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
                for label in labels.values()
            ))
            self.assertFalse(labels[''].pixmap().isNull())
            self.assertIsNone(dialog.selected_cluster())
            dialog.search.setText('3')
            self.assertTrue(dialog.list_widget.item(0).isHidden())
            dialog.candidate_button.click()
            self.assertEqual(dialog.search.text(), '')
            self.assertEqual(dialog.selected_cluster()['id'], '2')
            self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected)
            def double_click(button, mouse_button):
                center = button.rect().center()
                event = QMouseEvent(
                    QEvent.Type.MouseButtonDblClick, QPointF(center),
                    QPointF(button.mapToGlobal(center)), mouse_button, mouse_button,
                    Qt.KeyboardModifier.NoModifier,
                )
                QApplication.sendEvent(button, event)

            double_click(dialog.candidate_button, Qt.MouseButton.RightButton)
            self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected)
            dialog.search.setText('3')
            dialog.list_widget.setCurrentRow(1)
            double_click(dialog.candidate_button, Qt.MouseButton.LeftButton)
            self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
            self.assertEqual(dialog.selected_cluster()['id'], '2')

            occupied = ClusterSelectionDialog(window, candidate={
                'cluster_label': 2, 'student_id': '2', 'distance': 0.4832,
            }, candidate_occupied=True)
            self.assertFalse(occupied.candidate_button.isEnabled())
            double_click(occupied.candidate_button, Qt.MouseButton.LeftButton)
            self.assertEqual(occupied.result(), QDialog.DialogCode.Rejected)
            self.assertIsNone(occupied.selected_cluster())
            occupied.reject()

            manual = ClusterSelectionDialog(window, candidate={
                'cluster_label': 3, 'student_id': '3', 'distance': 0.1, 'manual': True,
            })
            self.assertIn('Ручной кластер: Петров Пётр', manual.candidate_button.accessibleName())
            self.assertIsNone(manual.selected_cluster())
            double_click(manual.candidate_button, Qt.MouseButton.LeftButton)
            self.assertEqual(manual.result(), QDialog.DialogCode.Accepted)
            self.assertEqual(manual.selected_cluster()['id'], '3')

            without_candidate = ClusterSelectionDialog(window, source_face=source_face)
            self.assertIsNone(without_candidate.candidate_button)
            self.assertIsNotNone(without_candidate.findChild(QFrame, 'clusterSelectionSourceFace'))
            without_candidate.reject()
            window.image_loader.cancel_all()
            window.image_loader.wait_for_done(5000)
            window.close()

    def test_assignment_searches_using_exact_face_without_assigning_it_first(self):
        first, selected = Face([0, 0, 5, 5]), Face([10, 0, 15, 5])
        record = ImageRecord('a.jpg', [first, selected], (100, 100), image_type='group', face_count=2)
        target = {'id': '2', 'student_id': 'A7K3-S001', 'name': 'Иванов'}
        candidate = {'cluster_label': 4, 'student_id': 'A7K3-S003',
                     'distance': 0.4832, 'input_revision': 'current'}
        selected.extra_data['nearest_portrait_candidate'] = candidate
        first.extra_data['nearest_portrait_candidate'] = {**candidate, 'cluster_label': 9}
        manager = SimpleNamespace(records={'a.jpg': record}, candidate_input_revision='current')
        manager.assign_manual_match = Mock()
        controller = SimpleNamespace(busy=False, start=Mock())
        window = SimpleNamespace(mode='matches', data_manager=manager, similar_faces_controller=controller,
                                 _get_cluster_item_data_by_id=lambda cid: target,
                                 _refresh_left_panel=Mock(), active_cluster_id='error_matches',
                                 _render_gallery=Mock())
        dialog = Mock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.selected_cluster.return_value = target
        with patch('_lib.editor_menus.ClusterSelectionDialog', return_value=dialog) as chooser:
            result = EditorMenuManager.assign_face_to_cluster(SimpleNamespace(window=window), 'a.jpg', 1, selected)
        chooser.assert_called_once_with(
            window, window, source_face=('a.jpg', tuple(selected.bbox)),
            candidate=candidate, candidate_occupied=False,
        )
        self.assertTrue(result)
        self.assertIsNone(first.student_id)
        self.assertIsNone(selected.student_id)
        manager.assign_manual_match.assert_not_called()
        window._refresh_left_panel.assert_not_called()
        controller.start.assert_called_once_with('2', {'a.jpg': 1}, dialog_parent=None, confirm_seeds=True)

    def test_create_from_cluster_selection_uses_original_face_and_respects_cancel(self):
        window = QWidget()
        self.addCleanup(window.close)
        viewer = QWidget(window)
        filename = 'a.jpg'
        first, face = Face([0, 0, 5, 5]), Face([10, 0, 15, 5])
        record = ImageRecord(filename, [first, face], (100, 100), image_type='group', face_count=2)
        student = StudentRecord("A7K3-S001", "Иванов", "Иван")
        manager = SimpleNamespace(
            records={filename: record}, available_students=lambda: (student,),
            assign_manual_match=Mock(), create_manual_person_cluster=Mock(return_value='6'),
        )
        window.mode, window.photo_session, window.data_manager = 'matches', 'STREET', manager
        window._refresh_left_panel = Mock()
        window.active_cluster_id = None
        window.similar_faces_controller = SimpleNamespace(busy=False, start_new_cluster=Mock())
        menu = EditorMenuManager(window)
        cluster_dialog = Mock()
        cluster_dialog.exec.return_value = CREATE_CLUSTER_RESULT
        student_dialog = Mock()
        student_dialog.selected_student_id.return_value = student.student_id
        with patch('_lib.editor_menus.ClusterSelectionDialog', return_value=cluster_dialog), \
                patch('_lib.editor_menus.StudentSelectionDialog', return_value=student_dialog) as chooser:
            student_dialog.exec.return_value = QDialog.DialogCode.Rejected
            self.assertFalse(menu.assign_face_to_cluster(filename, 1, face, parent=viewer))
            student_dialog.selected_student_id.assert_not_called()
            manager.create_manual_person_cluster.assert_not_called()
            window.similar_faces_controller.start_new_cluster.assert_not_called()

            student_dialog.exec.return_value = QDialog.DialogCode.Accepted
            self.assertTrue(menu.assign_face_to_cluster(filename, 1, face, parent=viewer))
            chooser.assert_called_with((student,), parent=viewer, photo_session='STREET')
            manager.create_manual_person_cluster.assert_not_called()
            manager.assign_manual_match.assert_not_called()
            cluster_dialog.selected_cluster.assert_not_called()
            window._refresh_left_panel.assert_not_called()
            window.similar_faces_controller.start_new_cluster.assert_called_once_with(
                student, filename, 1, dialog_parent=viewer
            )

    def test_assignment_dialog_prefers_the_live_candidate(self):
        window = QWidget()
        self.addCleanup(window.close)
        face = Face([0, 0, 5, 5], extra_data={'nearest_portrait_candidate': {
            'cluster_label': 2, 'student_id': 'A7K3-S002',
            'distance': 0.5, 'input_revision': 'current',
        }})
        record = ImageRecord('a.jpg', [face], (100, 100), image_type='group', face_count=1)
        candidate = {'cluster_label': 3, 'student_id': 'A7K3-S003', 'distance': 0.1, 'manual': True}
        manager = SimpleNamespace(records={'a.jpg': record}, candidate_input_revision='current',
                                  nearest_cluster_finder=SimpleNamespace(find=Mock(return_value=candidate)))
        window.mode, window.data_manager = 'matches', manager
        window.similar_faces_controller = SimpleNamespace(busy=False, index=object())
        menu = EditorMenuManager(window)
        dialog = Mock()
        dialog.exec.return_value = QDialog.DialogCode.Rejected
        with patch('_lib.editor_menus.ClusterSelectionDialog', return_value=dialog) as chooser:
            self.assertFalse(menu.assign_face_to_cluster('a.jpg', 0, face))
        manager.nearest_cluster_finder.find.assert_called_once_with(
            manager, window.similar_faces_controller.index, 'a.jpg', 0
        )
        chooser.assert_called_once_with(
            window, window, source_face=('a.jpg', tuple(face.bbox)),
            candidate=candidate, candidate_occupied=False,
        )

    def test_duplicate_is_not_assigned(self):
        known = Face([0, 0, 5, 5], student_id='A7K3-S001', extra_data={'matched_portrait_cluster_label': 2})
        unknown = Face([10, 0, 15, 5])
        record = ImageRecord('a.jpg', [known, unknown], (100, 100), image_type='group', face_count=2)
        candidate = {'cluster_label': 2, 'student_id': 'A7K3-S001',
                     'distance': 0.4832, 'input_revision': 'current'}
        unknown.extra_data['nearest_portrait_candidate'] = candidate
        manager = SimpleNamespace(records={'a.jpg': record}, assign_manual_match=Mock(),
                                  candidate_input_revision='current')
        target = {'id': '2', 'student_id': 'A7K3-S001', 'name': 'Иванов'}
        window = SimpleNamespace(mode='matches', data_manager=manager,
                                 similar_faces_controller=SimpleNamespace(busy=False),
                                 _get_cluster_item_data_by_id=lambda cid: target)
        dialog = Mock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.selected_cluster.return_value = target
        with patch('_lib.editor_menus.ClusterSelectionDialog', return_value=dialog) as chooser, \
             patch('_lib.editor_menus.QMessageBox.information'):
            result = EditorMenuManager.assign_face_to_cluster(SimpleNamespace(window=window), 'a.jpg', 1, unknown)
        self.assertFalse(result)
        chooser.assert_called_once_with(
            window, window, source_face=('a.jpg', tuple(unknown.bbox)),
            candidate=candidate, candidate_occupied=True,
        )
        manager.assign_manual_match.assert_not_called()

    def test_cancel_keeps_face_unchanged(self):
        face = Face([0, 0, 5, 5])
        face.extra_data['nearest_portrait_candidate'] = {
            'cluster_label': 2, 'student_id': 'A7K3-S001',
            'distance': 0.4832, 'input_revision': 'stale',
        }
        manager = SimpleNamespace(records={'a.jpg': ImageRecord(
            'a.jpg', [face], (100, 100), image_type='group', face_count=1)},
             assign_manual_match=Mock(), candidate_input_revision='current')
        window = SimpleNamespace(mode='matches', data_manager=manager,
                                 similar_faces_controller=SimpleNamespace(busy=False))
        dialog = Mock()
        dialog.exec.return_value = QDialog.DialogCode.Rejected
        with patch('_lib.editor_menus.ClusterSelectionDialog', return_value=dialog) as chooser:
            result = EditorMenuManager.assign_face_to_cluster(SimpleNamespace(window=window), 'a.jpg', 0, face)
        chooser.assert_called_once_with(window, window, source_face=('a.jpg', tuple(face.bbox)))
        self.assertFalse(result)
        manager.assign_manual_match.assert_not_called()
        self.assertIsNone(face.student_id)


if __name__ == '__main__':
    unittest.main()
