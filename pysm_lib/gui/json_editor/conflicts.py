"""Three-way comparison for editor drafts. Never infer identity across array edits."""

import json
from dataclasses import dataclass

MISSING = object()


def same(left, right):
    """JSON equality that keeps booleans, integers and floating point distinct."""
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    return left == right


def display(value):
    return "Отсутствует" if value is MISSING else json.dumps(value, ensure_ascii=False)


@dataclass
class Conflict:
    path: tuple
    before: object
    local: object
    current: object


class Changed(Exception):
    """Return to the GUI only after releasing the storage mutex."""

    def __init__(self, rows, snapshot):
        super().__init__("Контекст изменён")
        self.rows = rows
        self.snapshot = snapshot


def merge(before, local, current, path, rows, choices):
    if same(local, current) or same(before, current):
        return local
    if same(before, local):
        return current
    if all(isinstance(v, dict) for v in (before, local, current)):
        # A delete plus an insertion could be a rename. Keep the entire branch together.
        if not any(before.keys() - side.keys() and side.keys() - before.keys() for side in (local, current)):
            result = {}
            for key in dict.fromkeys([*local, *current, *before]):
                value = merge(before.get(key, MISSING), local.get(key, MISSING),
                              current.get(key, MISSING), path + (key,), rows, choices)
                if value is not MISSING:
                    result[key] = value
            return result
    if path not in choices:
        rows.append(Conflict(path, before, local, current))
    return current if choices.get(path) else local
