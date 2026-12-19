# Добавление нового режима генерации

Рабочий путь генератора:

```text
catalog/context data -> domain planner -> IDML execution -> validation/save
```

Новый режим должен быть самостоятельным модулем внутри `modes/<mode>/`.

## Новые файлы

Создать папку:

```text
scripts/Workflow2/InDesign/idsgn_spread_generator/modes/<mode>/
```

Минимальный набор:

```text
modes/<mode>/
├── __init__.py
├── planner.py
├── executor.py
├── logger.py
├── positioning.py
└── validation.py
```

Назначение:

- `planner.py` — строит domain plan из данных Каталогизатора, JSON/list и global vars.
- `executor.py` — выполняет plan через `pysm_idml`.
- `logger.py` — содержит сообщения и формат лога режима.
- `positioning.py` — выбирает fitting/crop/transform для изображений режима.
- `validation.py` — проверяет исходные данные режима.
- `__init__.py` — экспортирует публичные классы режима.

## Регистрация режима

Обновить:

```text
common/config.py
common/dispatcher.py
common/mode_dispatcher.py
common/source_validation.py
script_passport.json
manual.md
```

### `common/config.py`

Добавить имя режима в список поддерживаемых режимов и CLI choices.

### `common/dispatcher.py`

Добавить ветку построения domain plan.

### `common/mode_dispatcher.py`

Добавить запуск executor нового режима.

### `common/source_validation.py`

Добавить validator нового режима в `get_source_validator_class()`.

### `script_passport.json`

Добавить режим в UI-список параметра `generation_mode`.

### `manual.md`

Описать назначение режима, входные данные и особенности результата.

## Логирование

Mode-specific сообщения держать в `modes/<mode>/logger.py` или executor режима.

Учитывать `--log_sections`:

- `general`
- `validation`
- `resources`
- `plan`
- `text`
- `images`
- `positioning`
- `thumbnails`

## Positioning

Решения о fitting/crop должны быть рядом с режимом:

```text
modes/<mode>/positioning.py
```

Можно использовать общие функции из:

```text
common/positioning.py
common/smart_crop.py
pysm_idml.geometry
```

Но выбор алгоритма должен оставаться в режиме.

## Тесты

Добавить тесты в:

```text
_research/pysm_idml/tests/test_generation_domain.py
```

Если нужен новый IDML-метод библиотеки, добавить roundtrip-тест в:

```text
_research/pysm_idml/tests/test_package_roundtrip.py
```

Минимальная проверка:

```powershell
python -m compileall scripts\Workflow2\InDesign\idsgn_spread_generator scripts\Workflow2\InDesign\pysm_idml _research\pysm_idml\tests

$env:PYTHONPATH='scripts\Workflow2\InDesign\idsgn_spread_generator;scripts\Workflow2\InDesign'
python -m unittest _research.pysm_idml.tests.test_generation_domain -v

$env:PYTHONPATH='scripts\Workflow2\InDesign'
python -m unittest _research.pysm_idml.tests.test_package_roundtrip -v
```
