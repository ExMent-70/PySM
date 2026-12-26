"""Редактирование JSON в черновике параметров рабочего процесса."""

from ...models import ContextVariableModel
from .window import edit_json_variable, is_schema_variable, target_name_for_schema


class WorkflowJsonDraft:
    """Контекст редактора без доступа к файлам, общей памяти и IPC."""

    def __init__(self, variables: dict[str, ContextVariableModel], name: str):
        self.variables = variables.copy()
        self.name = name

    def get_variable(self, key):
        item = self.variables.get(key)
        # После выбора типа json новая строка ещё не имеет значения.
        # Редактор откроет пустой объект и запишет его только по «Сохранить».
        if item is None or (key == self.name and item.value is None):
            return None
        return item.model_dump()

    def exists(self, key):
        return self.get_variable(key) is not None

    def set(self, key, value, *, var_type, commit=False):
        previous = self.variables.get(key)
        item = previous.model_copy() if previous else ContextVariableModel()
        item.type = var_type
        item.value = value
        self.variables[key] = item

    def remove(self, key, *, commit=False):
        self.variables.pop(key, None)

    def apply_changes(self, prepare):
        """Публикуем обе записи только после успешной проверки всей пары."""
        pending = WorkflowJsonDraft(self.variables, self.name)
        result = prepare(pending)
        self.variables = pending.variables
        return result


def edit_workflow_json(parent, variables, name, title):
    """Вернуть обновлённый черновик или None при отмене и отсутствии правок."""
    if variables[name].read_only:
        raise ValueError(f"Переменная '{name}' защищена от записи.")
    target = name
    if is_schema_variable(name):
        owner = target_name_for_schema(name)
        item = variables.get(owner)
        if item and item.type == "json" and isinstance(item.value, (dict, list)):
            target = owner

    draft = WorkflowJsonDraft(variables, target)
    result = edit_json_variable(
        target,
        title=title,
        message=(
            "«Сохранить» перенесёт изменения в параметры рабочего процесса. "
            "Чтобы применить их, нажмите «ОК» в окне параметров."
        ),
        context=draft,
        parent=parent,
        apply_theme=False,
        open_schema=target != name,
    )
    return draft.variables if result.saved and result.changed else None
