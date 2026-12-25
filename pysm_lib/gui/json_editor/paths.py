"""Typed tree addresses and the subset representable by PySM v1 paths."""

from collections.abc import Iterator
from typing import Any

Address = tuple[str | int, ...]


def supported(key: str | int) -> bool:
    return isinstance(key, int) or bool(key and not any(c in key for c in ".{}"))


def dotted(parts: Address) -> str:
    return ".".join(map(str, parts))


def entries(value: Any, parts: Address = ()) -> Iterator[tuple[Address, Any]]:
    """Walk real keys, never splitting a literal key on a period."""
    children = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
    for key, child in children:
        path = parts + (key,)
        yield path, child
        yield from entries(child, path)


def unsafe_keys(data: Any) -> list[str]:
    return [repr(parts) for parts, _ in entries(data) if not supported(parts[-1])]
