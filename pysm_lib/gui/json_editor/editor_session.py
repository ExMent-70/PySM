"""Prepare and verify the variable and its optional display schema as one change."""

from copy import deepcopy

from ...context_variable_ops import read_context_value, remove_context_value, write_context_value
from .conflicts import Changed, Conflict, MISSING, merge, same
from .paths import entries
from .schema_validation import checked_schema


def snapshot(context, name, schema_mode):
    """Read values and relevant metadata, keeping absence distinct from JSON null."""
    result = {}
    for key in ([name] if schema_mode else [name, name + "__schema"]):
        item = read_context_value(context, key)
        if item.exists:
            result[key] = (deepcopy(item.value), item.var_type or "json", item.read_only)
    return result


def value_of(snapshot, key):
    return snapshot[key][0] if key in snapshot else MISSING


def structure(value):
    if value is MISSING:
        return None
    return (type(value), {parts: type(v) for parts, v in entries(value)})


def save_draft(editor, data, decisions=None):
    """Resolve independent changes, then verify that each requested write took effect."""
    name = editor.var_name
    schema_name = name + "__schema"
    original = editor.baseline
    local = {name: data}
    if not editor.schema_mode:
        if editor.keep_original_schema or (editor.schema_locked and same(editor.initial_schema, editor.schema_data)):
            if schema_name in original:
                local[schema_name] = value_of(original, schema_name)
        elif editor.schema_data is not None:
            local[schema_name] = deepcopy(editor.schema_data)
    old = {k: v[0] for k, v in original.items()}

    def prepare(ctx):
        actual = snapshot(ctx, name, editor.schema_mode)
        current = {k: v[0] for k, v in actual.items()}
        if name in actual and actual[name][1] != "json":
            raise ValueError(f"Тип переменной '{name}' изменён. Откройте редактор заново.")
        for key, (_, kind, _) in actual.items():
            if kind != original.get(key, (None, "json"))[1]:
                raise ValueError(f"Тип '{key}' изменён извне. Откройте редактор заново.")
        choices = {}
        if decisions and same(decisions[0], actual):
            choices = decisions[1]
        rows = []
        # Structural edits can change the meaning of schema paths and array indices.
        before_shape = structure(old.get(name, MISSING))
        remote_shape = structure(current.get(name, MISSING))
        local_shape = structure(data)
        before_schema = old.get(schema_name, MISSING)
        merged = merge(old, local, current, (), rows, choices)
        related = (
            (remote_shape != before_shape and not same(local.get(schema_name, MISSING), before_schema))
            or (local_shape != before_shape and not same(current.get(schema_name, MISSING), before_schema))
            or (local_shape != remote_shape and (rows or () in choices))
        )
        if related and not same(local, current):
            rows.clear()
            if () not in choices:
                rows.append(Conflict((), old, local, current))
            merged = current if choices.get(()) else local
        if rows:
            raise Changed(rows, actual)
        if name not in merged:
            raise ValueError("Переменная удалена. Вернитесь в редактор или отмените изменения.")
        if not isinstance(merged[name], (dict, list)):
            raise ValueError("Актуальное значение больше не является объектом или массивом.")
        if schema_name in merged and not editor.keep_original_schema:
            checked_schema(merged[name], merged[schema_name])
        changed = False
        for key in (name, schema_name):
            desired = merged.get(key, MISSING)
            fix_type = key == schema_name and not editor.keep_original_schema and actual.get(key, (None, "json"))[1] != "json"
            if same(desired, current.get(key, MISSING)) and not fix_type:
                continue
            if actual.get(key, (None, None, False))[2]:
                raise ValueError(f"Переменная '{key}' защищена от записи.")
            if desired is MISSING:
                remove_context_value(ctx, key, commit=False)
            else:
                write_context_value(ctx, key, deepcopy(desired), var_type="json", commit=False)
            written = read_context_value(ctx, key)
            if not same(written.value if written.exists else MISSING, desired):
                raise ValueError(f"Невозможно записать '{key}'. Проверьте родительский путь и права.")
            changed = True
        return deepcopy(merged[name]), changed

    if hasattr(editor.context, "apply_changes"):
        return editor.context.apply_changes(prepare)
    # Legacy external context adapters expose only set/remove/commit.
    result = prepare(editor.context)
    if result[1]:
        editor.context.commit()
    return result
