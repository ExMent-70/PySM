"""Shared album previews and optional, bounded background preparation."""

from __future__ import annotations

from collections import deque
import logging
from pathlib import Path
from threading import BoundedSemaphore, Event
from typing import Hashable, Iterable

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtGui import QImage

from .async_loader import AsyncImageLoader, AsyncImageResult
from .models import ImageRequest
from .qt_cache import QtImageCache

logger = logging.getLogger(__name__)


class AlbumPreviewCache(QtImageCache):
    """One disk budget per shoot. Both gallery and editor use identical keys."""

    PROFILE = "album-v1"
    MEMORY_BYTES = 256 * 1024**2
    DISK_BYTES = 2 * 1024**3
    THREADS = 2
    SIZE = 1600
    QUALITY = 90
    _decode_slots = BoundedSemaphore(THREADS)

    def __init__(self, folder: Path, *, memory_bytes: int = MEMORY_BYTES):
        self.root = Path(folder) / ".thumbnails" / self.PROFILE
        super().__init__(self.root, memory_bytes, disk_limit_bytes=self.DISK_BYTES)

    def _decode_source(self, request: ImageRequest) -> QImage:
        # The catalog shares a larger pool with unrelated template requests.
        with self._decode_slots:
            return super()._decode_source(request)

    @classmethod
    def request_for(cls, path: Path) -> ImageRequest:
        return ImageRequest(path, (cls.SIZE, cls.SIZE), mode="fit", allow_upscale=False,
                            variant=f"{cls.PROFILE}.jpeg.q{cls.QUALITY}")

    def submit(self, loader: AsyncImageLoader, path: Path, channel: Hashable,
               *, background: bool = False) -> int:
        return loader.request(
            self.request_for(path), cache=self, channel=channel, persist=True,
            disk_format="JPG", quality=self.QUALITY, priority=-1 if background else 1,
        )

    def needs_preview(self, path: Path) -> bool:
        """Check the derivative without opening the original photo or touching its mtime."""
        try:
            key = self.key_for(self.request_for(path))
            cached = self._cache.disk.get_path(key, ".jpg")
            if cached is None:
                return True
            # Avoid an LRU timestamp update or a full-size RAM entry on every startup.
            with cached.open("rb") as stream:
                if stream.read(2) == b"\xff\xd8":
                    stream.seek(-2, 2)
                    if stream.read(2) == b"\xff\xd9":
                        return False
            self._cache.disk.discard(key, ".jpg")
            return True
        except FileNotFoundError:
            return path.is_file()
        except OSError:
            return True


class AlbumPreviewQueue(QObject):
    """Check disk hits off-thread, feeding at most two pending background jobs."""

    progress = Signal(int, int, int)  # completed, missing, cached
    finished = Signal()
    _checked = Signal(object, object, int)

    def __init__(self, loader: AsyncImageLoader, cache: AlbumPreviewCache, parent=None):
        super().__init__(parent)
        self.loader = loader
        self.cache = cache
        self._token = Event()
        self._checks = 0
        self._waiting: deque[Path] = deque()
        self._active: dict[Hashable, Path] = {}
        self._total = self._done = self._cached = 0
        self._checked.connect(self._begin)
        loader.imageReady.connect(self._completed)

    @property
    def is_idle(self) -> bool:
        return not (self._checks or self._waiting or self._active)

    def cancel(self) -> None:
        """Detach only prefetch subscribers; a visible photo may still need the job."""
        self._token.set()
        self._waiting.clear()
        for channel in self._active:
            self.loader.cancel(channel)
        self._active.clear()

    def prepare(self, paths: Iterable[Path]) -> None:
        self.cancel()
        unique = tuple(dict.fromkeys(paths))
        self._token = token = Event()
        self._checks += 1

        def check():
            missing = []
            try:
                for path in unique:
                    if token.is_set():
                        break
                    if self.cache.needs_preview(path):
                        missing.append(path)
            finally:
                self._checked.emit(token, missing, len(unique) - len(missing))

        self.loader.pool.start(check, -1)

    @Slot(object, object, int)
    def _begin(self, token, missing, cached):
        self._checks -= 1
        if token.is_set():
            return
        self._waiting.extend(missing)
        self._done, self._total, self._cached = 0, len(missing), cached
        self._advance()

    def _advance(self):
        while self._waiting and len(self._active) < self.cache.THREADS:
            path = self._waiting.popleft()
            channel = (self._token, path)
            self._active[channel] = path
            self.cache.submit(self.loader, path, channel, background=True)
        if self._active:
            self.progress.emit(self._done, self._total, self._cached)
        else:
            self.finished.emit()

    @Slot(object)
    def _completed(self, result: AsyncImageResult):
        path = self._active.pop(result.channel, None)
        if path is None:
            return
        if result.image.isNull():
            logger.warning("Не удалось подготовить превью %s: %s", path, result.error)
        self._done += 1
        self._advance()
