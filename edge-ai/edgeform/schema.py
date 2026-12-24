"""EdgeForm pose trace v1. All keypoints refer to the source image, in pixels."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Iterable, Iterator, Mapping


SCHEMA_VERSION = 1
COORDINATE_SYSTEM = "source_pixels_xy"
COCO17 = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)


def _object(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the range of a finite number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be a finite number")
    return converted


def _integer(value: object, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer ≥ {minimum}")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


@dataclass(frozen=True)
class Keypoint:
    x: float
    y: float
    confidence: float

    @classmethod
    def from_dict(cls, data: object) -> Keypoint:
        fields = _object(data, "keypoint")
        confidence = _number(fields.get("confidence"), "confidence")
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be in [0, 1]")
        return cls(_number(fields.get("x"), "x"), _number(fields.get("y"), "y"), confidence)


@dataclass(frozen=True)
class Person:
    person_id: str | int
    keypoints: Mapping[str, Keypoint]

    @classmethod
    def from_dict(cls, data: object) -> Person:
        fields = _object(data, "person")
        person_id = fields.get("person_id")
        if type(person_id) is not int:
            person_id = _string(person_id, "person_id")
        points = _object(fields.get("keypoints"), "keypoints")
        for name in points:
            if name not in COCO17:
                raise ValueError(f"Unknown v1 COCO joint {name!r}")
        return cls(person_id, {name: Keypoint.from_dict(point) for name, point in points.items()})


@dataclass(frozen=True)
class Frame:
    timestamp_ms: float
    width: int
    height: int
    model: str
    backend: str
    people: tuple[Person, ...]
    frame_index: int | None = None
    schema_version: int = SCHEMA_VERSION
    coordinate_system: str = COORDINATE_SYSTEM

    @classmethod
    def from_dict(cls, data: object) -> Frame:
        fields = _object(data, "frame")
        if type(fields.get("schema_version")) is not int or fields["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
        if fields.get("coordinate_system", COORDINATE_SYSTEM) != COORDINATE_SYSTEM:
            raise ValueError(f"coordinate_system must be {COORDINATE_SYSTEM}")
        timestamp = _number(fields.get("timestamp_ms"), "timestamp_ms")
        if timestamp < 0:
            raise ValueError("timestamp_ms must be nonnegative")
        people = fields.get("people")
        if not isinstance(people, list):
            raise ValueError("people must be an array")
        parsed_people = tuple(Person.from_dict(person) for person in people)
        if len({person.person_id for person in parsed_people}) != len(parsed_people):
            raise ValueError("person_id must be unique within each frame")
        return cls(
            timestamp, _integer(fields.get("width"), "width", 1),
            _integer(fields.get("height"), "height", 1), _string(fields.get("model"), "model"),
            _string(fields.get("backend"), "backend"), parsed_people,
            _integer(fields["frame_index"], "frame_index", 0) if "frame_index" in fields else None,
        )


def read_trace(lines: Iterable[str]) -> Iterator[Frame]:
    """Stream frames from JSONL. Invalid frame order is reported with its line number."""
    last_timestamp = -1.0
    last_index = -1
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            frame = Frame.from_dict(json.loads(line))
            if frame.timestamp_ms <= last_timestamp:
                raise ValueError("timestamp_ms must increase strictly")
            if frame.frame_index is not None:
                if frame.frame_index <= last_index:
                    raise ValueError("frame_index must increase strictly")
                last_index = frame.frame_index
        except ValueError as exc:
            raise ValueError(f"Trace line {number}: {exc}") from exc
        last_timestamp = frame.timestamp_ms
        yield frame
