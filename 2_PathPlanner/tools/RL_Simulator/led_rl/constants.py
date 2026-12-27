from enum import IntEnum


class Cell(IntEnum):
    UNKNOWN = -1
    OFF = 0
    RED = 1
    WHITE = 2
    GREEN = 3
    BLUE = 4


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    WAIT = 4


ACTION_DELTAS = {
    Action.UP: (-1, 0),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
    Action.RIGHT: (0, 1),
    Action.WAIT: (0, 0),
}

ACTION_NAMES_KO = {
    Action.UP: "위",
    Action.DOWN: "아래",
    Action.LEFT: "왼쪽",
    Action.RIGHT: "오른쪽",
    Action.WAIT: "대기",
}

CELL_COLORS = {
    Cell.UNKNOWN: "#7f8c8d",
    Cell.OFF: "#2c3e50",
    Cell.RED: "#e74c3c",
    Cell.WHITE: "#ecf0f1",
    Cell.GREEN: "#2ecc71",
    Cell.BLUE: "#3498db",
}
