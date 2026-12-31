"""Встраиваемые в HTML миниатюры ручных кластеров без портретов."""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice
from pysm_lib.pysm_image_cache import ImageRequest, QtImageCache


def _face_crop(bbox, shape) -> tuple[float, float, float, float] | None:
    """Переводит bbox из координат анализа в квадрат относительно всего снимка."""

    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    if not isinstance(shape, (list, tuple)) or len(shape) < 2:
        return None
    try:
        height, width = map(float, shape[:2])
        left, top, right, bottom = map(float, bbox)
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(map(math.isfinite, (height, width, left, top, right, bottom))):
        return None
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    if left >= right or top >= bottom:
        return None
    side = min(width, height, max(right - left, bottom - top) * 1.5)
    x = min(width - side, max(0, (left + right - side) / 2))
    y = min(height - side, max(0, (top + bottom - side) / 2))
    # Из-за округления дробных bbox на правом или нижнем краю сумма может превысить 1.
    w, h = side / width, side / height
    return min(x / width, 1 - w), min(y / height, 1 - h), w, h


def _preview_uri(cache: QtImageCache, path: Path, photo: dict, label: str, size: int) -> str | None:
    """Ищет именно назначенное лицо, даже если на снимке оно не первое."""

    shape = photo.get("original_shape") or cache.source_size(path)[::-1]
    for face in photo["faces"]:
        if str(face.get("matched_portrait_cluster_label")).strip() != label:
            continue
        crop = _face_crop(face.get("bbox"), shape)
        if crop is None:
            continue
        request = ImageRequest(path, (size, size), crop=crop, allow_upscale=True)
        image = cache.load(request, persist=False)
        if image.isNull():
            continue
        buffer = QBuffer()
        if not buffer.open(QIODevice.OpenModeFlag.WriteOnly):
            continue
        try:
            if image.save(buffer, "JPEG", 90):
                return "data:image/jpeg;base64," + bytes(buffer.data().toBase64()).decode("ascii")
        finally:
            buffer.close()
    return None


def build_manual_previews(
    manual: dict, target_data: dict, target_dir: Path, sorted_dir: Path | None, size: int
) -> dict[str, dict]:
    """Берёт первый доступный фрагмент из текущей съёмки без записи файлов на диск."""

    cache = QtImageCache(target_dir, memory_limit_bytes=16 * 1024 * 1024)
    roots = [(target_dir / "JPG").resolve()]
    if sorted_dir:
        roots.append(sorted_dir.resolve())
    previews = {}
    for label, match in manual.items():
        for index, entry in enumerate(match["group_photos"]):
            path = (target_dir / entry["rel_path"]).resolve()
            if not any(path.is_relative_to(root) for root in roots) or not path.is_file():
                continue
            photo = target_data[entry["filename"]]
            uri = _preview_uri(cache, path, photo, label, size)
            if uri:
                previews[label] = {"src": uri, "index": index}
                break
    return previews
