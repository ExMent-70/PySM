"""Background workers for scanning, copying and publishing assignments."""

from __future__ import annotations

from dataclasses import dataclass
import os
import tempfile
from pathlib import Path
from typing import Literal

from PySide6.QtCore import QLockFile, QThread, Signal

from .assignment_core import (
    BuildResult,
    build_assignments,
    publishability_issues,
    save_assignments,
)
from .copy_service import CopySummary, copy_selected_files
from .destination_inventory import analysis_version
from .roster import StudentRoster, load_roster
from .signatures import SelectionSignature, file_signature
from .storage import load_document
from .virtual_locations import VirtualLocations

try:
    from pysm_lib.pysm_progress_reporter import IS_RUNNING_UNDER_PYSM, tqdm
except ImportError:
    IS_RUNNING_UNDER_PYSM = False
    tqdm = None


Operation = Literal["refresh", "copy", "build"]


@dataclass(frozen=True)
class BuildRequest:
    """Immutable paths used by a background operation."""

    student_list_file: Path
    analysis_dir: Path
    dest_dir: Path
    assignment_path: Path
    selection_signature: SelectionSignature
    session_name: str
    photo_session: str
    source_dir: Path | None = None  # Only for the separate copy operation.
    exclude_dirs: tuple[str, ...] = ()
    draft: VirtualLocations | None = None
    plan_version: str | None = None
    confirmed_stale: tuple = ()
    list_id: str = ""


@dataclass(frozen=True)
class OperationOutcome:
    """Result transferred from a worker to the GUI thread."""

    operation: Operation
    result: BuildResult
    copy_summary: CopySummary | None = None
    assignment_saved: bool = False
    selection_signature: SelectionSignature = None
    analysis_signature: str = ""
    plan_version: str | None = None
    stale: tuple = ()
    roster: StudentRoster | None = None
    outdated: bool = False


def plan_version(path: Path) -> str | None:
    """Compare file contents even if a replacement reused the timestamp."""
    try:
        return analysis_version(path)
    except FileNotFoundError:
        return None


def backup_plan(path: Path) -> None:
    """Replace the last backup only after a complete write."""
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(path.read_bytes())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path.with_suffix(".json.bak"))
    finally:
        temporary.unlink(missing_ok=True)


class PhotoSelectionOperationWorker(QThread):
    """Execute all filesystem-heavy stages outside the GUI thread."""

    stageChanged = Signal(str)
    progressChanged = Signal(int, int)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, request: BuildRequest, operation: Operation, parent=None):
        super().__init__(parent)
        if operation not in {"refresh", "copy", "build"}:
            raise ValueError(f"Неизвестная операция: {operation}")
        self.request = request
        self.operation = operation
        self.analysis_signature = ""
        self.plan_version = request.plan_version
        self.stale = ()
        self.roster = None

    def _build(self) -> BuildResult:
        """Retain the original calculation and validate the requested session."""
        request = self.request
        self.stageChanged.emit("Загрузка списка учеников…")
        self.roster = load_roster(request.student_list_file)
        if request.list_id and request.list_id != self.roster.list_id:
            raise ValueError("Список учеников заменён. Откройте план заново.")
        load_document(
            request.analysis_dir / "photo_selection.json",
            self.roster,
            request.session_name, request.photo_session,
        )
        if self.operation == "copy":
            from .copy_core import build_copy_selection

            if request.source_dir is None:
                raise ValueError("Для копирования не указана исходная папка.")
            return build_copy_selection(
                analysis_dir=request.analysis_dir, source_dir=request.source_dir,
                dest_dir=request.dest_dir, exclude_dirs=request.exclude_dirs,
            )
        return build_assignments(
            student_list_file=request.student_list_file,
            analysis_dir=request.analysis_dir,
            dest_dir=request.dest_dir,
            exclude_dirs=request.exclude_dirs,
            stage=self.stageChanged.emit,
            progress=self.progressChanged.emit,
        )

    def _restore_virtual(self, result):
        """Use an open editor's draft on every rescan, including publication."""
        request = self.request
        draft = request.draft
        if draft is None:
            self.stageChanged.emit("Загрузка существующего плана вёрстки…")
            self.plan_version = plan_version(request.assignment_path)
            draft = VirtualLocations.read(request.assignment_path, result.list_id)
        self._check_plan()
        result.virtual = draft
        self.stageChanged.emit("Восстановление виртуальных назначений…")
        self.stale = draft.stale(result.assignments, self.progressChanged.emit)

    def _check_plan(self):
        path = self.request.assignment_path
        if plan_version(path) != self.plan_version:
            raise ValueError(f"План изменён другим окном: {path}. Запись остановлена. Откройте план заново.")

    def _publish(self, result):
        """Serialize simultaneous saves and recheck the plan before replacement."""
        path = self.request.assignment_path
        lock = QLockFile(str(path) + ".lock")
        if not lock.tryLock(0):
            raise ValueError(f"Не удалось заблокировать план для записи: {path}")
        try:
            self._check_plan()
            if self.plan_version is not None:
                backup_plan(path)

            def current():
                self._check_plan()
                return self._inputs_are_current()

            save_assignments(path, result, inputs_current=current)
            self.plan_version = plan_version(path)
        finally:
            lock.unlock()

    def _selection_is_current(self) -> bool:
        selection_path = self.request.analysis_dir / "photo_selection.json"
        return file_signature(selection_path) == self.request.selection_signature

    def _inputs_are_current(self) -> bool:
        folder = self.request.analysis_dir
        return (
            self._selection_is_current()
            and self.roster_version == file_signature(self.request.student_list_file)
            and analysis_version(folder / "info_faces.json") == self.analysis_signature
        )

    def _outcome(
        self,
        result: BuildResult,
        summary: CopySummary | None = None,
        saved: bool = False,
        *,
        current: bool = True,
    ) -> OperationOutcome:
        return OperationOutcome(
            self.operation,
            result,
            summary,
            saved,
            self.request.selection_signature,
            self.analysis_signature,
            self.plan_version,
            self.stale,
            self.roster,
            outdated=not current,
        )

    def run(self) -> None:
        """Scan inputs and perform the requested stage only while selection is current."""
        try:
            self.stageChanged.emit("Проверка исходных данных…")
            self.roster_version = file_signature(self.request.student_list_file)
            self.analysis_signature = analysis_version(self.request.analysis_dir / "info_faces.json")
            result = self._build()
            if self.operation == "build" and not result.has_errors:
                self.stageChanged.emit("Проверка готовности плана вёрстки…")
                result.issues.extend(publishability_issues(result))
            if self.operation == "refresh" or (
                self.operation == "build" and (self.request.draft is not None or not result.has_errors)
            ):
                self._restore_virtual(result)
            if not self._inputs_are_current():
                self.completed.emit(self._outcome(result, current=False))
                return
            if result.has_errors:
                self.completed.emit(self._outcome(result))
                return

            summary: CopySummary | None = None
            if self.operation == "copy":
                self.stageChanged.emit("Копирование выбранных файлов…")
                summary = copy_selected_files(
                    result,
                    self.request.source_dir,
                    self.request.dest_dir,
                    progress_factory=tqdm if IS_RUNNING_UNDER_PYSM else None,
                )
                result.issues.extend(summary.issues)
                if any(issue.severity == "error" for issue in summary.issues):
                    self.completed.emit(self._outcome(result, summary))
                    return
                if not self._inputs_are_current():
                    self.completed.emit(
                        self._outcome(result, summary, current=False)
                    )
                    return
                self.stageChanged.emit("Повторное сканирование целевой папки…")
                result = self._build()

            saved = False
            if self.operation == "build" and not result.has_errors:
                if not self._inputs_are_current():
                    self.completed.emit(
                        self._outcome(result, summary, current=False)
                    )
                    return
                if result.virtual.conflicts(result.real_names) or (
                    self.stale and self.stale != self.request.confirmed_stale
                ):
                    self.completed.emit(self._outcome(result, summary))
                    return
                for student, number, _ in self.stale:
                    result.virtual.moves.pop((student, number))
                self.stale = ()
                self.stageChanged.emit("Создание photo_assignments.json…")
                self._publish(result)
                saved = True

            self.completed.emit(self._outcome(result, summary, saved))
        except Exception as exc:
            message = str(exc)
            self.failed.emit(message)
