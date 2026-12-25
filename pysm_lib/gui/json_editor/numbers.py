"""Numeric schema rules shared by validation, editing and reset."""

from math import isfinite


def numeric(value):
    return type(value) is int or (type(value) is float and isfinite(value))


def limits_error(field, value):
    if type(value) not in (int, float):
        return ""
    for key in ("min", "max", "step"):
        if key in field and not numeric(field[key]):
            return f"{key} должно быть конечным числом"
    if "min" in field and "max" in field and field["min"] > field["max"]:
        return "Минимум больше максимума"
    if "step" in field and (field["step"] <= 0 or
                            (type(value) is int and field["step"] % 1)):
        return "Шаг должен быть положительным и соответствовать типу числа"
    decimals = field.get("decimals", 0)
    if type(decimals) is not int or decimals < 0:
        return "decimals должно быть целым неотрицательным числом"
    return ""


def range_error(field, value):
    if type(value) not in (int, float):
        return ""
    if not numeric(value):
        return "Требуется конечное число"
    for key, sign in (("min", 1), ("max", -1)):
        bound = field.get(key)
        if numeric(bound) and sign * value < sign * bound:
            return f"Значение вне диапазона ({key} = {bound})"
    return ""


def reset_hint(field, value):
    if "default" not in field:
        return "Значение по умолчанию не задано"
    default = field["default"]
    if type(default) is not type(value):
        return "Тип значения по умолчанию не совпадает с типом параметра"
    problem = range_error(field, default)
    if problem:
        return f"Сброс недоступен. {problem}"
    if value == default:
        return "Уже установлено значение по умолчанию"
    return f"Сбросить значение по умолчанию\nТекущее значение — {value}\nПо умолчанию — {default}"
