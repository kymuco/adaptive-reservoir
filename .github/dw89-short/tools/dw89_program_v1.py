import re


class Blocked(RuntimeError):
    pass


def require(ok, code):
    if not ok:
        raise Blocked(code)


def hex64(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None
