"""Shared asynchronous image-cache lifecycle for photo_selection."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from pysm_lib.pysm_image_cache import AlbumPreviewCache, AlbumPreviewQueue, AsyncImageLoader


class PhotoSelectionImagePipeline(QObject):
    """Own the shared cache and worker pool used by GUI image previews."""

    shutdownFinished = Signal()

    def __init__(self, dest_dir: Path, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.cache = AlbumPreviewCache(dest_dir)
        self.loader = AsyncImageLoader(self.cache, parent=self, max_threads=self.cache.THREADS)
        self.queue = AlbumPreviewQueue(self.loader, self.cache, self)
        self._closed = False
        self._shutdown_timer = QTimer(self)
        self._shutdown_timer.setInterval(25)
        self._shutdown_timer.timeout.connect(self._poll_shutdown)

    @property
    def is_closed(self) -> bool:
        return self._closed

    def shutdown(self) -> bool:
        """Begin non-blocking shutdown and return whether it is already done."""

        if self._closed:
            return True
        self.queue.cancel()
        self.loader.cancel_all()
        if self.queue.is_idle and self.loader.is_idle:
            self._closed = True
            return True
        self._shutdown_timer.start()
        return False

    @Slot()
    def _poll_shutdown(self) -> None:
        if not self.queue.is_idle or not self.loader.is_idle:
            return
        self._shutdown_timer.stop()
        self._closed = True
        self.shutdownFinished.emit()
