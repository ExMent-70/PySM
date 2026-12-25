"""Read v1 display schemas without discarding extensions or guessing invalid bindings."""

from copy import deepcopy
from dataclasses import dataclass
from enum import Enum

from ...pysm_icons import ICON_CATEGORIES
from .model import field_defaults
from .numbers import limits_error, range_error
from .paths import dotted, entries, unsafe_keys


class State(Enum):
    MISSING = "missing"
    VALID = "valid"
    INCOMPLETE = "incomplete"
    INVALID = "invalid"
    UNSUPPORTED = "unsupported"


@dataclass
class Report:
    state: State
    draft: dict | None
    messages: list[str]

    @property
    def blocked(self):
        return self.state in (State.INVALID, State.UNSUPPORTED)


ICONS = {icon for names in ICON_CATEGORIES.values() for icon in names}


def inspect_schema(data, schema, *, kind="json", repair=False):
    """Return a normalized copy. Only explicit repair changes incompatible known properties."""
    if kind is None:
        return Report(State.MISSING, None, [])
    if kind != "json":
        return Report(State.INVALID, None, [f"Тип переменной схемы — {kind!r}. Требуется json."])
    if not isinstance(schema, dict) or not isinstance(schema.get("fields", {}), dict):
        return Report(State.INVALID, None, ["Схема и fields должны быть объектами JSON."])
    if schema.get("version", 1) != 1 or isinstance(schema.get("version"), bool):
        return Report(State.UNSUPPORTED, None, [f"Версия схемы {schema['version']!r} не поддерживается."])
    bad = unsafe_keys(data)
    if bad:
        return Report(State.INVALID, None, ["Путь нельзя представить в схеме версии 1 — " + key for key in bad])
    # Resolve legacy short names only from the input. Generated fields belong
    # to one path and must not become defaults for a later, unrelated node.
    original_fields = schema.get("fields", {})
    draft = deepcopy(schema)
    fields = draft.setdefault("fields", {})
    invalid = [f"{p} — свойства поля должны быть объектом." for p, f in fields.items() if not isinstance(f, dict)]
    if invalid:
        return Report(State.INVALID, None, invalid)

    messages = []
    incomplete = "fields" not in schema
    if incomplete:
        messages.append("Отсутствует fields. Поля добавлены в черновик.")
    used = set()
    for parts, value in entries(data):
        path = dotted(parts)
        key = parts[-1]
        if path not in fields:
            if isinstance(key, int):
                continue
            if key in original_fields:
                used.add(key)
            fields[path] = deepcopy(original_fields.get(key, {}))
        used.add(path)
        field = fields[path]
        defaults = field_defaults(key, value)
        missing = defaults.keys() - field.keys()
        if missing:
            incomplete = True
            messages.append(f"{path} — дополнены свойства {', '.join(sorted(missing))}.")
            for prop in defaults:
                field.setdefault(prop, defaults[prop])
        for prop in ("label", "description", "icon"):
            if not isinstance(field[prop], str):
                messages.append(f"{path} — {prop} должно быть строкой. Исправьте вручную.")
        icon = field["icon"]
        if isinstance(icon, str) and icon and icon not in ICONS:
            messages.append(f"{path} — неизвестная иконка {icon}. Имя сохранено.")
        if field["widget"] != defaults["widget"]:
            messages.append(f"{path} — widget {field['widget']!r}. Рекомендуется {defaults['widget']}.")
            if repair:
                field["widget"] = defaults["widget"]
        problem = limits_error(field, value) or range_error(field, value)
        if problem:
            messages.append(f"{path} — {problem}. Исправьте вручную.")
        if "default" in field:
            default = field["default"]
            if type(default) is not type(value) or isinstance(value, (list, dict)):
                messages.append(f"{path} — несовместимый default. Сброс недоступен.")
            elif problem := range_error(field, default):
                messages.append(f"{path} — default. {problem}.")
    for path in fields.keys() - used:
        messages.append(f"{path} — ключ отсутствует. Свойства сохранены.")
    return Report(State.INCOMPLETE if incomplete else State.VALID, draft, messages)


def checked_schema(data, schema):
    """Reject unusable imports before replacing either draft."""
    report = inspect_schema(data, schema)
    if report.blocked:
        raise ValueError("\n".join(report.messages))
    return report.draft
