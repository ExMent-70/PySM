"""Coordinate background face search and explicit, main-thread assignments."""

from collections import OrderedDict
import logging
from threading import Event

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtWidgets import QDialog, QMessageBox, QProgressDialog

from .editor_viewer import ImageViewer
from .similar_faces import FaceEmbeddingIndex, SearchCancelled, face_address
from .similar_faces_dialog import SimilarFacesDialog
from .strategies.matches import has_assigned_person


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
        self.progress_dialog = None
        self.result = None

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

    def start(self, target_id: str, seeds: dict[str, int], dialog_parent=None) -> None:
        """Snapshot current faces after the original manual batch has committed."""

        if self.busy or not seeds:
            return
        w = self.window
        manager = w.data_manager
        target = w._get_cluster_item_data_by_id(target_id)
        if not target or not target.get("student_id"):
            return
        try:
            seed_addresses = tuple(
                face_address(fname, pos, manager.records[fname].faces[pos])
                for fname, pos in seeds.items()
            )
            candidates, identities = [], {}
            for fname, record in manager.records.items():
                if fname in seeds or any(f.extra_data.get("is_reference") for f in record.faces):
                    continue
                if has_assigned_person(record, target_id, target.get("student_id") or ""):
                    continue
                is_group = record.image_type == "group"
                if not is_group:
                    continue
                for position, face in enumerate(record.faces):
                    if face.is_trash or face.extra_data.get("matched_portrait_cluster_label") is not None:
                        continue
                    address = face_address(fname, position, face)
                    candidates.append(address)
                    identities[(fname, position)] = face
        except (ValueError, KeyError, IndexError) as exc:
            QMessageBox.warning(w, "Поиск похожих лиц", str(exc))
            return
        if not candidates:
            self._status("Других неопознанных лиц для поиска нет.")
            return
        self.busy = True
        self.manager = manager
        self.dialog_parent = dialog_parent or w
        self.target_id = target_id
        self.student_id = target["student_id"]
        self.target_name = target["name"]
        self.identities = identities
        self.cancel = Event()
        self.result = None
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
        try:
            if self.cancel.is_set() or self.window.data_manager is not self.manager:
                self._status("Поиск похожих лиц отменён. Ручное назначение сохранено в памяти.")
                return
            hits, skipped, error = self.result or ([], 0, "Поиск не вернул результат.")
            if error:
                if error != "cancelled":
                    QMessageBox.warning(
                        self.window, "Поиск похожих лиц",
                        error + "\nРучное назначение сохранено в памяти.",
                    )
                return
            self._review(hits, skipped)
        except Exception as exc:
            logger.exception("Similar face confirmation failed")
            QMessageBox.warning(
                self.window, "Проверка похожих лиц",
                f"Не удалось завершить проверку: {exc}\n"
                "Ранее подтверждённые назначения сохранены в памяти.",
            )
        finally:
            self.busy = False
            self.identities = {}
            self.manager = None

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

    def _review(self, hits, skipped: int) -> None:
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
            self._status("Похожих неопознанных лиц не найдено." + note)
            return
        entries = []
        missing_photos = 0
        for filename, group in groups.items():
            path = w._get_image_path(filename)
            if not path.is_file():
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
                                    info_note=" ".join(notes))
        outcome = dialog.exec()
        selected_hits = dialog.selected_hits() if outcome == QDialog.DialogCode.Accepted else []
        dialog.deleteLater()
        if outcome != QDialog.DialogCode.Accepted:
            self._status("Пакетная проверка отменена. Ручное назначение сохранено в памяти." + note)
            return
        assigned = 0
        processed = set()
        for hit in selected_hits:
            if self.cancel.is_set() or w.data_manager is not self.manager:
                break
            filename = hit.address.filename
            if filename in processed:
                continue
            target = w._get_cluster_item_data_by_id(self.target_id)
            if (
                not target or target.get("student_id") != self.student_id
                or self._current_face(hit.address) is None
            ):
                continue
            record = self.manager.records[filename]
            if has_assigned_person(record, self.target_id, self.student_id):
                continue
            if self.cancel.is_set() or self._current_face(hit.address) is None:
                break
            self.manager.assign_manual_match(
                filename, self.target_id, self.student_id, hit.address.position
            )
            processed.add(filename)
            assigned += 1
        w._refresh_left_panel()
        if w.active_cluster_id:
            w._render_gallery(w.active_cluster_id, preserve_state=True)
        QMessageBox.information(
            w, "Проверка похожих лиц",
            f"Выбрано фотографий: {len(selected_hits)}. Назначено: {assigned}.\n"
            f"Пропущено при проверке: {len(selected_hits) - assigned}.\n"
            "Для записи изменений на диск нажмите «Сохранить»." + note,
        )
