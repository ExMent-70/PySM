# Обзор IDML-библиотек

## Рассмотренные варианты

- `PatrickAgostini/idml-schema`
- `dimelords/idmllib`
- `Starou/SimpleIDML`
- `coffeelog03/simpleIdml2026`
- собственная библиотека `pysm_idml`

## Вывод

Полностью переходить на стороннюю библиотеку сейчас невыгодно.

Текущий рабочий путь:

```text
развивать pysm_idml, используя идеи idmllib и выборочно идеи SimpleIDML
```

## Почему не полный переход на SimpleIDML

SimpleIDML полезна для XML-driven шаблонов, где документ заранее проектируется вокруг XML Structure.

Текущие шаблоны PySM устроены иначе:

- используются labels;
- выбирается активная мастер-страница;
- выполняется override master items;
- клонируются spreads;
- графика заменяется по frame labels;
- `placeholder_map` связывает label и папку фото.

Полный переход на SimpleIDML потребовал бы перепроектировать шаблоны и Каталогизатор.

## Почему сохраняем идеи idmllib

`idmllib` полезна как архитектурный ориентир:

- package preservation;
- typed model поверх XML;
- UID tracking;
- dependency/resource thinking;
- document/spread/story abstractions;
- явная работа с `ItemTransform` и `GeometricBounds`.

Готовых методов для всех задач PySM там нет, но подход хорошо совпадает с направлением `pysm_idml`.

## Текущий статус pysm_idml

`pysm_idml` уже закрывает основные задачи генератора:

- open/save IDML;
- inspection;
- validation;
- assign master;
- override master graphics/text;
- clone spread;
- replace text;
- replace links;
- add image child to empty frame;
- add/update/remove page items;
- group clone/swap/hide/move;
- fitting/crop/explicit transform;
- anchor-based positioning.

## Что можно взять из SimpleIDML позже

Низкий приоритет:

- идеи XML Structure для будущих шаблонов;
- data merge-like подход для повторяющихся текстовых блоков;
- упрощённый declarative layer поверх `pysm_idml`.

Это должно быть отдельным экспериментом, а не заменой текущего pipeline.
