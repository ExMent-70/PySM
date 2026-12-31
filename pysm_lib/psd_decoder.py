"""PSD/PSB decoding for previews and full-quality export, independent of Qt."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import logging
from pathlib import Path
from threading import BoundedSemaphore
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

PSD_SUFFIXES = frozenset({".psd", ".psb"})
# A layered document can occupy many times its file size during decoding.
_COMPOSITE_SLOTS = BoundedSemaphore(2)


_reading = ContextVar("pysm_psd_reading", default=False)


def _keep_message(record: logging.LogRecord) -> bool:
    """Silence only known opaque Photoshop metadata in our decoder."""
    if not _reading.get() or record.levelno >= logging.ERROR:
        return True
    message = record.getMessage()
    return not (
        message in {
            "Unknown image resource 1092",
            "Unknown image resource 1097",
            "Unknown key: b'TlpD'",
            "Unknown metadata key b'caiM'",
        }
        or message.startswith(("Unknown tagged block: b'TlpD',",
                               "Unknown tagged block: <Tag.CAI: b'CAI '>,"))
    )


for _name in ("psd_tools.psd.image_resources", "psd_tools.psd.tagged_blocks"):
    logging.getLogger(_name).addFilter(_keep_message)


@contextmanager
def _reading_document():
    token = _reading.set(True)
    try:
        yield
    finally:
        _reading.reset(token)


def psd_size(path: Path) -> tuple[int, int]:
    """Read document dimensions, never the size of the Photoshop thumbnail."""
    from psd_tools.psd.header import FileHeader

    with path.open("rb") as stream:
        header = FileHeader.read(stream)
    return header.width, header.height


def _thumbnail(path: Path) -> Image.Image | None:
    """Stop at image resources: no layer or composite data needed here."""
    from psd_tools import PSDImage
    from psd_tools.psd import PSD
    from psd_tools.psd.color_mode_data import ColorModeData
    from psd_tools.psd.header import FileHeader
    from psd_tools.psd.image_resources import ImageResources

    with _reading_document(), path.open("rb") as stream:
        record = PSD(header=FileHeader.read(stream),
                     color_mode_data=ColorModeData.read(stream),
                     image_resources=ImageResources.read(stream))
    return PSDImage(record).thumbnail()


def decode_psd(path: Path, *, preview_size: tuple[int, int] | None = None,
               export_rgb: bool = False) -> Image.Image:
    """Return detached Pillow pixels. Export never uses an embedded thumbnail."""
    from psd_tools import PSDImage
    from psd_tools.constants import ColorMode, Resource

    if preview_size and not export_rgb:
        try:
            thumb = _thumbnail(path)
            if thumb and thumb.width >= preview_size[0] and thumb.height >= preview_size[1]:
                thumb.load()
                return thumb
        except Exception:
            # A broken optional resource must not hide a readable composite.
            pass

    with _COMPOSITE_SLOTS, _reading_document(), path.open("rb") as stream:
        doc = PSDImage.open(stream)
        keep_profile = export_rgb and doc.color_mode == ColorMode.RGB
        image = doc.topil(apply_icc=not keep_profile)
        if image is None:
            raise ValueError(f"Нет сохранённого композитного изображения: {path}")
        if export_rgb:
            image = image.convert("RGB")
            if keep_profile:
                profile = doc.image_resources.get_data(Resource.ICC_PROFILE)
                if profile:
                    image.info["icc_profile"] = profile
        image.load()
        return image
