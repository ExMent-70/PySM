# TODO: idsgn_catalog

Актуальные отложенные задачи после подготовки к production.

## Производительность UI

- Перевести таблицу плейсхолдеров в `TemplateDialog` с множества `QWidget` в ячейках на `QAbstractTableModel` и delegates. Сейчас для каждой строки создаются `QComboBox`, `QCheckBox` и `QDoubleSpinBox`, что заметно утяжеляет открытие диалога на больших шаблонах.
- Вынести анализ IDML из `TemplateDialog.browse_for_template_file()` в worker-поток с индикатором прогресса, чтобы GUI не зависал на больших IDML.

## Контракты отображения
