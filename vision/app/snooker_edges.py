"""Identify hard examples in rectified table coordinates."""
from math import hypot


def near_rail(x, y, width, height):
    return min(x, width - x) <= .125 * width or min(y, height - y) <= .21 * height


def dark_edge_example(boxes, width, height):
    for ball in boxes:
        x, y = ball["x"], ball["y"]
        if ball["cls"] in ("black", "blue") and near_rail(x, y, width, height):
            if any(other["cls"] in ("pocket", "white") and
                   hypot(x - other["x"], y - other["y"]) <= 4 * ball.get("r", 15)
                   for other in boxes):
                return True
    return False
