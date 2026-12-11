# -*- coding: utf-8 -*-

"""
Модуль управления контекстными меню и действиями (Actions) редактора.
Обеспечивает логику вызова меню для списков, галереи и панели лиц.
"""

import logging
from pathlib import Path

from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QInputDialog,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QTextEdit,
)
from PySide6.QtCore import QEvent, Qt, QObject, Slot
from PySide6.QtGui import QAction, QKeySequence

from .editor_dialogs import (
    CREATE_CLUSTER_RESULT, ClusterSelectionDialog, RenameDialog, StudentSelectionDialog, ask_save_changes,
)
from .strategies.matches import has_assigned_person, saved_portrait_candidate

logger = logging.getLogger(__name__)

class EditorMenuManager(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self._face_assignment_actions: list[QAction] = []

    def bind_face_shortcuts(self) -> None:
        """Регистрирует команды панели лиц как горячие клавиши главного окна."""
        window = self.window
        if window.mode != "matches" or self._face_assignment_actions:
            return
        for text, key, create in (
            ("Идентифицировать лицо…", Qt.Key.Key_1, False),
            ("Создать кластер для этого лица…", Qt.Key.Key_0, True),
        ):
            action = QAction(text, window)
            action.setShortcut(QKeySequence(key))
            action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            action.setAutoRepeat(False)
            action.triggered.connect(lambda checked=False, create=create: self._run_face_shortcut(create))
            window.addAction(action)
            self._face_assignment_actions.append(action)

        QApplication.instance().focusChanged.connect(self._update_face_shortcuts)
        self._update_face_shortcuts(None, QApplication.focusWidget())

    def _update_face_shortcuts(self, _previous, focused) -> None:
        """Оставляет цифры для ввода текста и чисел, пока активно поле."""
        editing = False
        while focused is not None:
            if isinstance(focused, (QAbstractSpinBox, QComboBox)) or (
                isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit))
                and not focused.isReadOnly()
            ):
                editing = True
                break
            focused = focused.parentWidget()
        for action in self._face_assignment_actions:
            action.setEnabled(not editing)

    def _face_on_current_photo(self, item):
        """Возвращает адрес и лицо по исходному индексу, записанному в миниатюре."""
        window = self.window
        photo_item = window.image_list_widget.currentItem()
        if item is None or photo_item is None:
            return None
        photo_data = photo_item.data(Qt.ItemDataRole.UserRole)
        filename = photo_data.get("filename") if isinstance(photo_data, dict) else None
        if not filename:
            return None
        record = window.data_manager.records.get(filename)
        face_index = item.data(Qt.ItemDataRole.UserRole)
        if record is None or not isinstance(face_index, int) or not 0 <= face_index < len(record.faces):
            return None
        return filename, face_index, record, record.faces[face_index]

    @staticmethod
    def _is_assignable_face(record, face) -> bool:
        return (
            record.image_type == "group"
            and not face.is_trash
            and face.extra_data.get("matched_portrait_cluster_label") is None
        )

    def _run_face_shortcut(self, create: bool) -> None:
        """Запускает выбранную команду только для доступного неопознанного лица."""
        window = self.window
        if window.mode != "matches" or window.similar_faces_controller.busy:
            return
        item = window.face_details_widget.currentItem()
        if item is None or not item.isSelected():
            return
        selected = self._face_on_current_photo(item)
        if selected is None:
            return
        filename, face_index, record, face = selected
        if not self._is_assignable_face(record, face):
            return
        command = self._create_cluster_for_face if create else self.assign_face_to_cluster
        command(filename, face_index, face)

    def eventFilter(self, watched, event):
        """Обрабатывает цифры в открытом меню, где WindowShortcut недоступен."""
        if event.type() == QEvent.Type.KeyPress and event.modifiers() in (
            Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier,
        ):
            key = QKeySequence(event.key())
            for action in self._face_assignment_actions:
                if action.isEnabled() and action.shortcut() == key:
                    if not event.isAutoRepeat():
                        watched.close()
                        action.trigger()
                    return True
        return super().eventFilter(watched, event)

    @Slot(object)
    def rename_cluster_action(self, item):
        w = self.window
        data = item.data(Qt.ItemDataRole.UserRole)
        cid = data["id"]
        
        if w.mode == 'matches': return 
        if cid in ["trash", "error_matches"]: return
        if w.mode == 'face' and cid in ["group", "-1"]: return
        
        current_name = w.data_manager.strategy.normalize_cluster_name(data["name"])
        new_name = None
        
        if w.mode == 'face':
            students = w.data_manager.available_students(except_cluster_id=cid)
            dialog = StudentSelectionDialog(students, data.get("student_id", ""), w)
            dialog.setWindowTitle("Назначить или сменить ученика")
            if dialog.exec() == QDialog.Accepted:
                new_name = dialog.selected_student_id()
        elif w.mode == 'location':
            dialog = RenameDialog(w.predefined_cluster_names, current_name, w)
            if dialog.exec() == QDialog.Accepted:
                new_name = dialog.get_selected_name()
        else:
            text, ok = QInputDialog.getText(w, "Переименование", "Имя:", text=current_name)
            if ok: new_name = text
            
        if new_name and new_name.strip():
            try:
                w.data_manager.rename_cluster(dict(), cid, new_name.strip())
                w._refresh_left_panel()
            except ValueError as exc:
                QMessageBox.warning(w, "Назначение ученика", str(exc))

    def show_cluster_context_menu(self, pos):
        w = self.window
        item = w.cluster_list_widget.itemAt(pos)
        menu = QMenu()
        
        if w.mode == 'cleaning':
            act_empty = menu.addAction("Очистить корзину (удалить навсегда)")
            is_trash = bool(item and item.data(Qt.ItemDataRole.UserRole)["id"] == "trash")
            act_empty.setEnabled(is_trash)
            
            if act_empty.isEnabled():
                act_empty.triggered.connect(lambda: w._save_changes(silent=False))
                
        elif w.mode == 'matches':
            action_load = menu.addAction("📂 Открыть другую съемку (JSON)...")
            action_load.triggered.connect(self._load_other_session)
            if item: menu.addSeparator()
            
        elif w.mode != 'matches':
            create_label = (
                "Создать кластер для ученика"
                if w.mode == 'face'
                else "Создать кластер"
            )
            menu.addAction(create_label).triggered.connect(self._create_cluster)
            if item:
                rename_label = (
                    "Назначить/сменить ученика"
                    if w.mode == 'face'
                    else "Переименовать"
                )
                menu.addAction(rename_label).triggered.connect(
                    lambda: self.rename_cluster_action(item)
                )
                if w.mode == 'face':
                    menu.addSeparator()
                    gender_menu = menu.addMenu("Принудительно установить пол")
                    gender_menu.addAction("Мужской (Male)").triggered.connect(lambda: self._set_cluster_gender(item, "Male"))
                    gender_menu.addAction("Женский (Female)").triggered.connect(lambda: self._set_cluster_gender(item, "Female"))                

        menu.exec(w.cluster_list_widget.mapToGlobal(pos))

    def _set_cluster_gender(self, item, gender: str):
        w = self.window
        if not item: return
        cid = item.data(Qt.ItemDataRole.UserRole)["id"]
        
        if cid in["group", "-1", "trash", "error_matches"]: 
            QMessageBox.warning(w, "Внимание", "Для этого кластера нельзя изменить пол.")
            return
            
        w.data_manager.set_cluster_gender(cid, gender)
        w._refresh_left_panel() 
        
        if w.active_cluster_id == cid:
            w._render_gallery(cid) 
            if hasattr(w, 'face_details_widget') and w.face_details_widget.count() > 0:
                current_face_item = w.face_details_widget.currentItem()
                if current_face_item:
                    w._on_face_item_clicked(current_face_item)

    def _load_other_session(self):
        w = self.window
        if w._export_is_running():
            QMessageBox.warning(
                w,
                "Смена сессии",
                "Дождитесь завершения текущего экспорта.",
            )
            return
        if w.data_manager.has_changes():
            reply = ask_save_changes(
                w, "Смена сессии",
                "Есть несохраненные изменения. Сохранить перед переключением?",
            )
            if reply == QMessageBox.StandardButton.Cancel: return
            if reply == QMessageBox.StandardButton.Save:
                if not w._save_changes(silent=False):
                    return

        file_path, _ = QFileDialog.getOpenFileName(
            w, 
            "Выберите файл данных (info_faces.json / info_group_faces.json)",
            str(w.working_dir),
            "JSON Files (info_faces.json)"
        )
        
        if not file_path: return
        
        success, message = w.begin_working_session_switch(Path(file_path))
        if not success:
            QMessageBox.critical(w, "Ошибка смены сессии", message)

    def _create_cluster(self):
        w = self.window
        new_name = None
        
        # В location имя выбирается из предопределённого списка.
        if w.mode == 'face':
            available_students = w.data_manager.available_students()
            if not available_students:
                QMessageBox.information(
                    w,
                    "Создание кластера",
                    "В файле *.list нет свободных записей учеников.",
                )
                return
            dialog = StudentSelectionDialog(available_students, parent=w)
            dialog.setWindowTitle("Ученик для нового кластера")
            if dialog.exec() == QDialog.Accepted:
                new_name = dialog.selected_student_id()
        elif w.mode == 'location':
            dialog = RenameDialog(w.predefined_cluster_names, "", w)
            dialog.setWindowTitle("Новый кластер локации")
            if dialog.exec() == QDialog.Accepted:
                new_name = dialog.get_selected_name()
        # --- Стандартная логика (для face и cleaning) ---
        else:
            text, ok = QInputDialog.getText(w, "Новый кластер", "Имя:")
            if ok: new_name = text
            
        # Создаем кластер, если пользователь ввел/выбрал имя и не нажал Отмена
        if new_name and new_name.strip():
            try:
                w.data_manager.create_cluster(dict(), new_name.strip())
                w._refresh_left_panel()
            except ValueError as exc:
                QMessageBox.warning(w, "Создание кластера", str(exc))

    def show_gallery_context_menu(self, pos):
        w = self.window
        item = w.image_list_widget.itemAt(pos)
        if not item: return
        menu = QMenu()
        
        if w.mode == 'location':
            action = menu.addAction("📸 Сделать обложкой локации")
            action.triggered.connect(lambda: self._set_cover_action(item))
            
        if w.mode == 'cleaning':
            action_trash_face = menu.addAction("🗑️ Переместить лицо в корзину")
            action_trash_face.triggered.connect(lambda: self._trash_item_face(item))
            
            action_trash_photo = menu.addAction("🗑️ Переместить все лица с фото в корзину")
            action_trash_photo.triggered.connect(lambda: self._trash_item_all_faces(item))
            
        if not menu.isEmpty():
            menu.exec(w.image_list_widget.mapToGlobal(pos))

    def _set_cover_action(self, item):
        w = self.window
        fname = item.data(Qt.ItemDataRole.UserRole)["filename"]
        cid = w.active_cluster_id
        if not cid: return
        w.data_manager.set_location_cover(cid, fname)
        w._refresh_left_panel()

    def _trash_item_face(self, item):
        w = self.window
        user_data = item.data(Qt.ItemDataRole.UserRole)
        fname = user_data["filename"]
        face_idx = user_data.get("face_index")
        
        if face_idx is None: return
        
        w.data_manager.move_images_to_cluster(
            dict(), "trash", "🗑️ КОРЗИНА", [fname], {fname:[face_idx]}
        )
        w._refresh_left_panel()
        w._render_gallery(w.active_cluster_id, preserve_state=True)

    def _trash_item_all_faces(self, item):
        w = self.window
        user_data = item.data(Qt.ItemDataRole.UserRole)
        fname = user_data["filename"]
        
        w.data_manager.move_images_to_cluster(
            dict(), "trash", "🗑️ КОРЗИНА", [fname], None
        )
        w._refresh_left_panel()
        w._render_gallery(w.active_cluster_id, preserve_state=True)

    def show_face_details_context_menu(self, pos):
        w = self.window
        if w.mode in['cleaning', 'location']:
            return

        item = w.face_details_widget.itemAt(pos)
        selected = self._face_on_current_photo(item)
        if selected is None:
            return
        filename, face_index, record, face = selected
        
        target_id = None
        if w.mode == "matches" and record.image_type == "group":
            target_id = face.extra_data.get('matched_portrait_cluster_label')
        elif face.cluster_label is not None:
            target_id = face.cluster_label
        elif face.extra_data.get('matched_portrait_cluster_label') is not None:
            target_id = face.extra_data.get('matched_portrait_cluster_label')

        menu = QMenu(w)
        action_open = menu.addAction("📂 Перейти к кластеру")
        
        if target_id is not None:
            target_id_str = str(target_id)
            action_open.triggered.connect(lambda: self._activate_cluster_by_id(target_id_str))
        else:
            action_open.setEnabled(False)
            action_open.setText("Кластер не определен")

        if w.mode == "matches" and self._is_assignable_face(record, face):
            # Меню и горячие клавиши работают с одной и той же текущей миниатюрой.
            w.face_details_widget.setCurrentItem(item)
            w.face_details_widget.setFocus(Qt.FocusReason.MouseFocusReason)
            menu.addSeparator()
            menu.addActions(self._face_assignment_actions)
            menu.installEventFilter(self)
        elif w.mode == "matches" and record.image_type == "group" and target_id is not None and not face.is_trash:
            menu.addSeparator()
            menu.addAction("Отменить идентификацию лица").triggered.connect(
                lambda: self.unassign_face_from_cluster(filename, face_index, face)
            )

        menu.exec(w.face_details_widget.mapToGlobal(pos))
        menu.deleteLater()

    def unassign_face_from_cluster(self, filename, face_index, face, parent=None) -> bool:
        """Снимает назначение с лица, по которому открыли контекстное меню."""
        w = self.window
        if w.mode != "matches" or w.similar_faces_controller.busy:
            return False
        manager = w.data_manager
        record = manager.records.get(filename)
        if not record or not 0 <= face_index < len(record.faces) or record.faces[face_index] is not face:
            return False
        if not manager.unassign_face_match(filename, face_index):
            return False

        active_id = w.active_cluster_id
        w._refresh_left_panel()
        if active_id == w.active_cluster_id:
            w._render_gallery(active_id, preserve_state=True)
        if parent is not None:
            parent.refresh_face_assignments()
        return True

    def assign_face_to_cluster(self, filename, face_index, face, parent=None):
        """Открывает общую проверку исходного лица и похожих кандидатов."""
        w = self.window
        manager = w.data_manager
        if w.mode != 'matches' or w.similar_faces_controller.busy:
            return False
        candidate = saved_portrait_candidate(face, getattr(manager, 'candidate_input_revision', None))
        record = manager.records.get(filename)
        finder = getattr(manager, 'nearest_cluster_finder', None)
        if (finder and record and 0 <= face_index < len(record.faces)
                and record.faces[face_index] is face and self._is_assignable_face(record, face)):
            candidate = finder.find(manager, w.similar_faces_controller.index, filename, face_index) or candidate
        source_face = (filename, tuple(face.bbox))
        if record and candidate and not face.is_trash and face.extra_data.get('matched_portrait_cluster_label') is None:
            occupied = has_assigned_person(
                record, str(candidate['cluster_label']), candidate['student_id'], face_index
            )
            dialog = ClusterSelectionDialog(
                w, parent or w, source_face=source_face, candidate=candidate, candidate_occupied=occupied
            )
        else:
            dialog = ClusterSelectionDialog(w, parent or w, source_face=source_face)
        result = dialog.exec()
        create_cluster = result == CREATE_CLUSTER_RESULT
        target = dialog.selected_cluster() if result == QDialog.DialogCode.Accepted else None
        dialog.deleteLater()
        if not create_cluster and not target:
            return False
        record = manager.records.get(filename)
        if (w.data_manager is not manager or not record or record.image_type != 'group'
                or not 0 <= face_index < len(record.faces) or record.faces[face_index] is not face
                or face.is_trash or face.extra_data.get('matched_portrait_cluster_label') is not None):
            title = "Создание кластера" if create_cluster else "Назначение невозможно"
            QMessageBox.warning(parent or w, title, "Лицо больше недоступно или уже назначено.")
            return False
        if create_cluster:
            return self._create_cluster_for_face(filename, face_index, face, parent=parent)

        cid, student_id = str(target['id']), target['student_id']
        current = w._get_cluster_item_data_by_id(cid)
        if not current or current.get('student_id') != student_id:
            QMessageBox.warning(parent or w, "Назначение невозможно", "Выбранный кластер больше недоступен.")
            return False
        if has_assigned_person(record, cid, student_id, face_index):
            QMessageBox.information(parent or w, "Назначение невозможно",
                f"На фотографии {filename} ученик «{target['name']}» уже назначен.\n\n"
                "Назначить ему второе лицо на той же фотографии нельзя.")
            return False
        w.similar_faces_controller.start(
            cid, {filename: face_index}, dialog_parent=parent, confirm_seeds=True,
        )
        return True

    def _create_cluster_for_face(self, filename, face_index, face, parent=None) -> bool:
        """Выбирает ученика и запускает поиск, не создавая кластер заранее."""
        w = self.window
        if w.mode != 'matches' or w.similar_faces_controller.busy:
            return False
        manager = w.data_manager
        dialog_parent = parent or w
        students = manager.available_students()
        if not students:
            QMessageBox.information(dialog_parent, "Создание кластера", "В списке нет учеников без кластера.")
            return False
        dialog = StudentSelectionDialog(
            students, parent=dialog_parent, photo_session=getattr(w, "photo_session", None)
        )
        dialog.setWindowTitle("Ученик для нового кластера")
        student_id = dialog.selected_student_id() if dialog.exec() == QDialog.DialogCode.Accepted else None
        dialog.deleteLater()
        if not student_id:
            return False
        student = next((item for item in students if item.student_id == student_id), None)
        if student is None:
            return False
        record = manager.records.get(filename)
        if (w.data_manager is not manager or not record or not 0 <= face_index < len(record.faces)
                or record.faces[face_index] is not face or not self._is_assignable_face(record, face)):
            QMessageBox.warning(dialog_parent, "Создание кластера", "Выбранное лицо больше недоступно.")
            return False
        w.similar_faces_controller.start_new_cluster(student, filename, face_index, dialog_parent=parent)
        return True

    def _activate_cluster_by_id(self, cluster_id: str):
        w = self.window
        if w.search_bar.text():
            w.search_bar.clear()
            
        for i in range(w.cluster_list_widget.count()):
            item = w.cluster_list_widget.item(i)
            data = item.data(Qt.ItemDataRole.UserRole)
            
            if str(data["id"]) == str(cluster_id):
                w.cluster_list_widget.setCurrentItem(item)
                w.cluster_list_widget.scrollToItem(item)
                w.cluster_list_widget.setFocus()
                return
        
        QMessageBox.information(w, "Поиск", f"Кластер с ID {cluster_id} не найден в текущем списке.")
