"""Rules for matching and ranking album originals, independent of the UI."""

from pathlib import Path
import re


LAYOUT_READY_SUFFIXES = (".psd", ".jpg", ".jpeg")
PHOTO_NUMBER = re.compile(r"(?<!\d)(\d{6})(?!\d)")
_CAPTURE_ONE_UUID = re.compile(
    r"\.\[[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\](?=(?: \(\d+\))?$)",
    re.IGNORECASE,
)


def photo_file_stem(path: Path) -> str:
    """Exclude Capture One UUID metadata, including on renamed copies."""
    return _CAPTURE_ONE_UUID.sub("", path.stem)


def is_layout_photo(path: Path) -> bool:
    """Check the filename only; each caller controls its own directory scan."""
    return not path.name.startswith(".") and path.suffix.casefold() in LAYOUT_READY_SUFFIXES


def variant_key(path: Path) -> tuple[int, str, str]:
    """Rank versions of one shot, never the different shots in a layout."""
    return LAYOUT_READY_SUFFIXES.index(path.suffix.casefold()), path.name.casefold(), path.name
