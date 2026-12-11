"""Coordinate background face search and explicit, main-thread assignments."""

from collections import OrderedDict
import logging
from threading import Event

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtWidgets import QDialog, QMessageBox, QProgressDialog

from .editor_viewer import ImageViewer
from .similar_faces import FaceAddress, FaceEmbeddingIndex, SearchCancelled, SimilarFace, face_address
from .similar_faces_dialog import SimilarFacesDialog
from .strategies.matches import has_assigned_person
from .student_roster import StudentRecord


logger = logging.getLogger(__name__)
DEFAULT_SIMILARITY_DISTANCE = 0.30


class SimilarFacesWorker(QObject):
    """Read only immutable addresses and vectors outside the GUI thread."""

    finished = Signal(object)
    progress = Signal(int)

    def __init__(self, index, directory, seeds, candidates, threshold, cancel):
        super().__init__()
        self.args = index, directory, seeds, candidates, threshold, cancel

    @Slot()
    def run(self) -> None:
        index, directory, seeds, candidates, threshold, cancel = self.args
        try:
            index.load(directory, cancel)
            hits, skipped = index.search(seeds, candidates, threshold, cancel, self.progress.emit)
            result = (hits, skipped, "")
        except SearchCancelled:
            result = ([], 0, "cancelled")
        except Exception as exc:
            logger.exception("Similar face search failed")
            result = ([], 0, str(exc))
        self.finished.emit(result)


class SimilarFacesController(QObject):
    """Keep search lifetime, session identity and confirmation queue together."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.dialog_parent = window
        self.thread = None
        self.worker = None
        self.busy = False
        self.cancel = Event()
        self.index = FaceEmbeddingIndex()
        self.manager = None
        self.target_id: str | None = None
        self.progress_dialog = None
        self.result = None
        self.source_hits = []
        self._assigned_source = None

    def reset_session(self) -> None:
        """Discard the previous session's embedding cache."""

        self.cancel.set()
        self.index = FaceEmbeddingIndex()

    def cancel_search(self) -> None:
        """Request cancellation without terminating the worker's thread."""

        self.cancel.set()

    def _status(self, text: str) -> None:
        self.window.status_bar.setRange(0, 1)
        self.window.status_bar.setValue(0)
        self.window.status_bar.setFormat(text)

    def start(self, target_id: str, seeds: dict[str, int], dialog_parent=None, *, confirm_seeds=False) -> None:
        """Ищет похожие лица для существующего кластера."""

        if self.busy or not seeds:
            return
        target = self.window._get_cluster_item_data_by_id(target_id)
        if not target or not target.get("student_id"):
            return
        student_id = target["student_id"]
        roster = self.window.data_manager.student_roster
        student = roster.get(student_id) if roster is not None else None
        target_name = student.display_name if student else target["name"]
        self._start_search(target_id, student_id, target_name, seeds, dialog_parent, confirm_seeds=confirm_seeds)

    def start_new_cluster(self, student: StudentRecord, filename: str, face_index: int, dialog_parent=None) -> None:
        """Ищет кандидатов до создания кластера для выбранного ученика."""
        self._start_search(None, student.student_id, student.display_name, {filename: face_index},
                           dialog_parent, confirm_seeds=True)

    def _start_search(self, target_id: str | None, student_id: str, target_name: str,
                      seeds: dict[str, int], dialog_parent, *, confirm_seeds: bool) -> None:
        """Собирает образцы и кандидатов без изменения назначений."""
        if self.busy:
            return
        w = self.window
        manager = w.data_manager
        seed_faces = {}
        for fname, pos in seeds.items():
            record = manager.records.get(fname)
            if record is None or not 0 <= pos < len(record.faces):
                return
            seed_faces[(fname, pos)] = record.faces[pos]
        self.busy = True
        self.manager = manager
        self.dialog_parent = dialog_parent or w
        self.target_id = target_id
        self.student_id = student_id
        self.target_name = target_name
        self.identities = seed_faces.copy() if confirm_seeds else {}
        self._assigned_source = next(iter(seed_faces.items())) if not confirm_seeds and len(seed_faces) == 1 else None
        # Эти адреса служат только для отображения; поиск использует сохранённые слоты.
        self.source_hits = [
            SimilarFace(FaceAddress(fname, pos, pos), 0.0, is_source=True)
            for fname, pos in seed_faces
        ] if confirm_seeds else []
        self.cancel = Event()
        self.result = None
        try:
            candidates = []
            for fname, record in manager.records.items():
                if fname in seeds or any(f.extra_data.get("is_reference") for f in record.faces):
                    continue
                if has_assigned_person(record, target_id, student_id):
                    continue
                is_group = record.image_type == "group"
                if not is_group:
                    continue
                for position, face in enumerate(record.faces):
                    if face.is_trash or face.extra_data.get("matched_portrait_cluster_label") is not None:
                        continue
                    address = face_address(fname, position, face)
                    candidates.append(address)
                    self.identities[(fname, position)] = face
            seed_addresses = tuple(
                face_address(fname, pos, face) for (fname, pos), face in seed_faces.items()
            ) if candidates else ()
        except (ValueError, KeyError, IndexError) as exc:
            self._complete(([], 0, str(exc)))
            return
        if not candidates:
            self._complete(([], 0, ""))
            return
        self.progress_dialog = QProgressDialog(
            "Поиск похожих неопознанных лиц…", "Отмена", 0, 100, self.dialog_parent
        )
        self.progress_dialog.setWindowTitle("Поиск похожих лиц")
        self.progress_dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.progress_dialog.setAutoClose(False)
        self.progress_dialog.setAutoReset(False)
        self.progress_dialog.canceled.connect(self.cancel_search)
        self.thread = QThread(self)
        self.worker = SimilarFacesWorker(
            self.index, manager.embeddings_dir, seed_addresses, tuple(candidates),
            w.spin_similarity_distance.value(), self.cancel,
        )
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.progress_dialog.setValue)
        self.worker.finished.connect(self._receive_result)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self._thread_finished)
        self.progress_dialog.show()
        self.thread.start()

    @Slot(object)
    def _receive_result(self, result) -> None:
        self.result = result

    @Slot()
    def _thread_finished(self) -> None:
        """Review only after the worker has stopped, including on window close."""

        self.thread.deleteLater()
        self.thread = self.worker = None
        self.progress_dialog.canceled.disconnect(self.cancel_search)
        self.progress_dialog.close()
        self.progress_dialog.deleteLater()
        self.progress_dialog = None
        self._complete(self.result or ([], 0, "Поиск не вернул результат."))

    def _complete(self, result) -> None:
        """Обрабатывает результат поиска, не меняя назначения при отмене."""
        pending_note = (
            "Назначения не изменены." if self.source_hits else "Ручное назначение сохранено в памяти."
        )
        try:
            hits, skipped, error = result
            if (self.cancel.is_set() or error == "cancelled"
                    or self.window.data_manager is not self.manager):
                self._status("Поиск похожих лиц отменён. " + pending_note)
                return
            if error and not self.source_hits:
                QMessageBox.warning(self.dialog_parent, "Поиск похожих лиц", error + "\n" + pending_note)
                return
            self._review([*self.source_hits, *hits], skipped, search_error=error)
        except Exception as exc:
            logger.exception("Similar face confirmation failed")
            QMessageBox.warning(
                self.dialog_parent, "Проверка похожих лиц",
                f"Не удалось завершить проверку: {exc}\n"
                "Ранее подтверждённые назначения сохранены в памяти.",
            )
        finally:
            self.busy = False
            self.identities = {}
            self.source_hits = []
            self._assigned_source = None
            self.manager = None
            self.target_id = None
            self.dialog_parent = self.window
            self.result = None

    def _current_face(self, address):
        """Reject stale results instead of assigning a different face at that index."""

        if self.window.data_manager is not self.manager:
            return None
        record = self.manager.records.get(address.filename)
        if record is None or record.image_type != "group" or not 0 <= address.position < len(record.faces):
            return None
        face = record.faces[address.position]
        if (
            face is not self.identities.get((address.filename, address.position))
            or face.is_trash
            or face.extra_data.get("matched_portrait_cluster_label") is not None
        ):
            return None
        return face

    def _assigned_source_preview(self):
        """Возвращает исходную миниатюру при переносе одного уже назначенного лица."""
        if self._assigned_source is None:
            return None
        (filename, index), face = self._assigned_source
        record = self.manager.records.get(filename)
        if record is None or not 0 <= index < len(record.faces) or record.faces[index] is not face:
            return None
        height, width = record.original_shape
        return face, self.window._get_image_path(filename), (width, height)

    def _review(self, hits, skipped: int, *, search_error="") -> None:
        """Пакетно проверяет кандидатов и повторно проверяет состояние перед назначением."""

        w = self.window
        groups = OrderedDict()
        for hit in hits:
            record = self.manager.records.get(hit.address.filename)
            if (record is not None and self._current_face(hit.address) is not None
                    and not has_assigned_person(record, self.target_id, self.student_id)):
                groups.setdefault(hit.address.filename, []).append(hit)
        note = f" Пропущено лиц без корректного эмбеддинга: {skipped}." if skipped else ""
        if not groups:
            self._status(("Исходное лицо больше недоступно для назначения." if self.source_hits
                          else "Похожих неопознанных лиц не найдено.") + note)
            return
        entries = []
        missing_photos = 0
        for filename, group in groups.items():
            path = w._get_image_path(filename)
            if not path.is_file() and not any(hit.is_source for hit in group):
                missing_photos += 1
                continue
            record = self.manager.records[filename]
            height, width = record.original_shape
            for hit in group:
                face = self._current_face(hit.address)
                if face is not None:
                    entries.append((hit, face, path, (width, height)))
        if not entries:
            self._status("Нет доступных фотографий для проверки." + note)
            return

        if self.source_hits:
            sources = [hit for hit, *_ in entries if hit.is_source]
            if not sources:
                self._status("Исходное лицо больше недоступно для назначения.")
                return
            if len(entries) == len(sources):
                # Нет дополнительных кандидатов: подтверждены исходные лица и целевой ученик.
                assigned = self._apply_selected_hits(sources)
                if assigned and search_error:
                    self._status(f"Поиск похожих лиц не выполнен: {search_error}")
                return

        def preview(hit):
            if self._current_face(hit.address) is None:
                return
            viewer = ImageViewer(self.manager, hit.address.filename, parent=w,
                                 target_face_index=hit.address.position,
                                 allow_face_assignment=False,
                                 image_cache=w.image_cache, image_loader=w.image_loader)
            viewer.exec()

        notes = []
        if skipped:
            notes.append(f"Пропущено лиц без корректного эмбеддинга: {skipped}.")
        if missing_photos:
            notes.append(f"Не найдены файлы фотографий: {missing_photos}.")
        dialog = SimilarFacesDialog(entries, self.target_name, self.dialog_parent, image_cache=w.image_cache,
                                    image_loader=w.image_loader, preview_callback=preview,
                                    info_note=" ".join(notes), source_preview=self._assigned_source_preview(),
                                    student_id=self.student_id)
        outcome = dialog.exec()
        selected_hits = dialog.selected_hits() if outcome == QDialog.DialogCode.Accepted else []
        dialog.deleteLater()
        if outcome != QDialog.DialogCode.Accepted:
            message = "Назначения не изменены." if self.source_hits else "Ручное назначение сохранено в памяти."
            self._status("Проверка отменена. " + message + note)
            return
        self._apply_selected_hits(selected_hits)

    def _apply_selected_hits(self, selected_hits) -> int:
        """Назначает только актуальные выбранные лица и обновляет галерею."""
        w = self.window
        cluster_id = self.target_id
        create_cluster = cluster_id is None
        assigned = 0
        processed = set()
        for hit in selected_hits:
            if self.cancel.is_set() or w.data_manager is not self.manager:
                break
            filename = hit.address.filename
            if filename in processed:
                continue
            face = self._current_face(hit.address)
            if face is None:
                continue
            record = self.manager.records[filename]
            if has_assigned_person(record, cluster_id, self.student_id):
                continue
            if cluster_id is None:
                # Первое отмеченное и доступное лицо становится основой нового кластера.
                try:
                    cluster_id = self.manager.create_manual_person_cluster(
                        filename, hit.address.position, self.student_id
                    )
                except ValueError as exc:
                    self._status(str(exc))
                    return 0
            else:
                if not create_cluster:
                    target = w._get_cluster_item_data_by_id(cluster_id)
                    if not target or target.get("student_id") != self.student_id:
                        break
                self.manager.assign_manual_match(filename, cluster_id, self.student_id, hit.address.position)
            if str(face.extra_data.get("matched_portrait_cluster_label")) != cluster_id:
                continue
            processed.add(filename)
            assigned += 1
        if assigned:
            active_id = w.active_cluster_id
            w._refresh_left_panel()
            if active_id and active_id == w.active_cluster_id:
                w._render_gallery(active_id, preserve_state=True)
            refresh_viewer = getattr(self.dialog_parent, "refresh_face_assignments", None)
            if refresh_viewer is not None:
                refresh_viewer()
        if assigned < len(selected_hits):
            self._status(f"Пропущено фотографий: {len(selected_hits) - assigned}. "
                         "Лицо или кластер больше недоступны для назначения.")
        return assigned
