"""Experimental duplicate suppression for a previously isolated, stationary lifter."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Box:
    xyxy: tuple[float, float, float, float]
    score: float

    @property
    def area(self):
        x0, y0, x1, y1 = self.xyxy
        return (x1 - x0) * (y1 - y0)

    @property
    def height(self):
        return self.xyxy[3] - self.xyxy[1]


def intersection(first, second):
    a, b = first.xyxy, second.xyxy
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def iou(first, second):
    overlap = intersection(first, second)
    return overlap / (first.area + second.area - overlap)


@dataclass(frozen=True)
class Selection:
    index: int | None
    status: str


class AnchoredDuplicateSelector:
    """Keep a unique body box when a second detection is likely its upper fragment.

    The caller supplies every candidate surviving its ordinary confidence and
    area gates. Every accepted crop is an existing current-frame detection.
    """

    def __init__(self):
        self.last_timestamp = None
        self.clear_anchor = None
        self.clear_timestamp = None
        self.clear_streak = 0

    def _clear(self):
        self.clear_anchor = None
        self.clear_timestamp = None
        self.clear_streak = 0

    def update(self, timestamp, boxes):
        if not isfinite(timestamp) or timestamp < 0 or (
            self.last_timestamp is not None and timestamp <= self.last_timestamp
        ):
            raise ValueError("Timestamps must be finite, nonnegative and strictly increasing")
        self.last_timestamp = timestamp
        for box in boxes:
            x0, y0, x1, y1 = box.xyxy
            if not all(isfinite(v) for v in (*box.xyxy, box.score)) or (
                not x0 < x1 or not y0 < y1 or not 0 <= box.score <= 1
            ):
                raise ValueError("Candidate must be a finite, positive-size detection")

        if len(boxes) == 1:
            box = boxes[0]
            continuous = (self.clear_anchor is not None and timestamp - self.clear_timestamp <= 145
                          and iou(box, self.clear_anchor) >= .50)
            self.clear_streak = self.clear_streak + 1 if continuous else 1
            self.clear_anchor, self.clear_timestamp = box, timestamp
            return Selection(0, "unambiguous")

        recent = self.clear_streak >= 2 and timestamp - self.clear_timestamp <= 145
        if len(boxes) == 2 and recent:
            index = int(boxes[1].area > boxes[0].area)
            body, fragment = boxes[index], boxes[1 - index]
            overlap = intersection(body, fragment)
            if (
                body.score >= .65 and body.score - fragment.score >= .15
                and iou(body, self.clear_anchor) >= .65
                and abs(body.xyxy[3] - self.clear_anchor.xyxy[3]) <= .14 * self.clear_anchor.height
                and .20 <= fragment.area / body.area <= .65
                and overlap / fragment.area >= .82
                and fragment.xyxy[3] <= body.xyxy[1] + .74 * body.height
            ):
                return Selection(index, "probable_nested_duplicate")
        self._clear()
        return Selection(None, "ambiguous" if boxes else "no_detection")
