"""Causal squat count experiment over EdgeForm's versioned pose frames."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from math import expm1, isfinite
from pathlib import Path

from edgeform.analyze import analyze
from edgeform.logic import _angle, _distance
from edgeform.schema import Frame, Keypoint, Person, read_trace


SIDES = ("left", "right")
CONFIDENCE_MIN = .35
MAX_GAP_MS = 200.001
MIN_CYCLE_MS = 450
MAX_CYCLE_MS = 12_000


@dataclass(frozen=True)
class Observation:
    angle: float
    height: float
    scale: float
    confidence: float
    hip: Keypoint
    ankle: Keypoint


def observe(frame: Frame, person: Person, side: str) -> Observation | None:
    points = [person.keypoints.get(f"{side}_{joint}") for joint in ("hip", "knee", "ankle")]
    if not all(p is not None and p.confidence >= CONFIDENCE_MIN
               and 0 <= p.x < frame.width and 0 <= p.y < frame.height for p in points):
        return None
    hip, knee, ankle = points
    upper, lower = _distance(hip, knee), _distance(knee, ankle)
    if min(upper, lower) < 4:
        return None
    return Observation(_angle(hip, knee, ankle), ankle.y - hip.y, upper + lower,
                       min(p.confidence for p in points), hip, ankle)


@dataclass(frozen=True)
class Result:
    phase: str
    event: str | None = None
    start_ms: float | None = None
    bottom_angle: float | None = None
    hip_drop_ratio: float | None = None


class LimbCycle:
    """Require observation of stance, a bottom and an upright return on one leg."""

    def __init__(self, use_hip: bool):
        self.use_hip = use_hip
        self.reset()

    def reset(self) -> None:
        self.last_time = None
        self.last_pose = None
        self.smooth = None
        self.stance = None
        self.stance_pose = None
        self.start = None
        self.dwell = None
        self.depth_seen = False
        self.minimum = None
        self.maximum_drop = None

    def gap(self, time: float) -> None:
        # Consecutive evidence cannot be earned across an unobserved sample.
        self.dwell = None
        self.smooth = None
        if self.last_time is not None and time - self.last_time > MAX_GAP_MS:
            self.reset()

    def held(self, time: float, condition: str | None, duration: float) -> bool:
        if condition is None:
            self.dwell = None
            return False
        if self.dwell is None or self.dwell[0] != condition:
            self.dwell = condition, time
            return False
        return time - self.dwell[1] >= duration

    def update(self, time: float, pose: Observation) -> Result:
        previous_time, previous_pose = self.last_time, self.last_pose
        if previous_pose is not None and (
            time - previous_time > MAX_GAP_MS
            or _distance(previous_pose.ankle, pose.ankle) > .24 * previous_pose.scale
            or _distance(previous_pose.hip, pose.hip) > .40 * previous_pose.scale
        ):
            self.reset()
        angle, height = pose.angle, pose.height
        if self.smooth is not None:
            smooth_angle, smooth_height = self.smooth
            gain = -expm1(-(time - self.last_time) / 55)
            angle = smooth_angle + gain * (angle - smooth_angle)
            height = smooth_height + gain * (height - smooth_height)
        self.smooth = angle, height
        self.last_time, self.last_pose = time, pose

        if self.stance is None:
            standing = angle >= 145 and height >= .60 * pose.scale
            if self.held(time, "stance" if standing else None, 90):
                self.stance = angle, height
                self.stance_pose = pose
                self.dwell = None
                return Result("ready")
            return Result("seeking_start")

        opening_angle, opening_height = self.stance
        scale = self.stance_pose.scale
        drop = (opening_height - height) / scale
        if _distance(self.stance_pose.ankle, pose.ankle) > .25 * scale:
            # Walking or a tracking relocation invalidates the stance reference.
            self.reset()
            return Result("seeking_start")

        if self.start is None:
            if opening_angle - angle >= 14 and (not self.use_hip or drop >= .03):
                self.start = time
                self.minimum, self.maximum_drop = angle, drop
            else:
                if angle >= 145 and angle > opening_angle and abs(drop) <= .08:
                    self.stance = angle, height
                    self.stance_pose = pose
                return Result("ready")

        elapsed = time - self.start
        if elapsed > MAX_CYCLE_MS:
            self.reset()
            return Result("seeking_start", "timeout")

        self.minimum = min(self.minimum, angle)
        self.maximum_drop = max(self.maximum_drop, drop)
        # The absolute bound guards against learning shallow movement as complete.
        # Flexion and hip descent must co-occur on consecutive observed frames.
        depth = (angle <= 108 and opening_angle - angle >= 46
                 and (not self.use_hip or drop >= .18))
        upright = (angle >= max(145, opening_angle - 15)
                   and (not self.use_hip or abs(drop) <= .10))
        if upright:
            if self.held(time, "return", 90):
                event = "rep" if self.depth_seen and elapsed >= MIN_CYCLE_MS else "partial"
                result = Result("ready", event, self.start, self.minimum, self.maximum_drop)
                self.start, self.dwell, self.depth_seen = None, None, False
                self.stance = angle, height
                self.stance_pose = pose
                return result
        else:
            self.depth_seen |= self.held(time, "bottom" if depth else None, 55)

        phase = "descending"
        if self.depth_seen:
            phase = "ascending" if angle >= self.minimum + 12 else "bottom"
        return Result(phase)


class SquatCounter:
    """Run independent per-side evidence with a shared, identity-aware count."""

    def __init__(self, variant="fused"):
        if variant not in ("fused", "knee_only"):
            raise ValueError(f"Unknown squat counting variant: {variant}")
        self.limbs = {side: LimbCycle(variant == "fused") for side in SIDES}
        self.timestamp = None
        self.identity = None
        self.reps = 0
        self.last_completion = -1.0
        self.last_partial = -1.0

    def _reset_limbs(self) -> None:
        for cycle in self.limbs.values():
            cycle.reset()

    def update(self, frame: Frame) -> dict:
        time = frame.timestamp_ms
        if not isfinite(time) or time < 0 or (self.timestamp is not None and time <= self.timestamp):
            raise ValueError("Timestamps must be finite, nonnegative and strictly increasing")
        self.timestamp = time
        if len(frame.people) != 1:
            self.identity = None
            self._reset_limbs()
            reason = "multiple_people" if frame.people else "no_person"
            return self._result(time, Result("unavailable"), reason=reason)

        person = frame.people[0]
        identity = (person.person_id, frame.width, frame.height, frame.model, frame.backend)
        if self.identity != identity:
            self.identity = identity
            self._reset_limbs()

        usable = []
        for side, cycle in self.limbs.items():
            sample = observe(frame, person, side)
            if sample is None:
                cycle.gap(time)
                continue
            result = cycle.update(time, sample)
            usable.append((side, sample, result))
        if not usable:
            return self._result(time, Result("unavailable"), reason="missing_joints")

        active = {"bottom": 4, "ascending": 3, "descending": 2, "ready": 1, "seeking_start": 0}
        side, sample, result = max(usable, key=lambda item: (
            item[2].event == "rep", active[item[2].phase], item[2].event == "partial", item[1].confidence,
        ))
        event = result.event
        if event == "rep":
            if result.start_ms <= self.last_completion:
                event = None
            else:
                self.reps += 1
                self.last_completion = time
        if event == "partial":
            other_active = any(entry[2].phase in ("ascending", "bottom") for entry in usable if entry[0] != side)
            if result.start_ms <= max(self.last_completion, self.last_partial) or other_active:
                event = None
            else:
                self.last_partial = time
        return self._result(time, result, side, sample, event)

    def _result(self, time, result, side=None, sample=None, event=None, reason=None):
        smooth = self.limbs[side].smooth if side is not None else None
        return {
            "timestamp_ms": time, "exercise": "squat", "phase": result.phase, "reps": self.reps,
            "angle_deg": None if sample is None else round(smooth[0] if smooth else sample.angle, 2),
            "raw_angle_deg": None if sample is None else round(sample.angle, 2),
            "side": side, "confidence": None if sample is None else round(sample.confidence, 4),
            "counted": event == "rep", "event": event, "reason": reason,
            "cycle_start_ms": result.start_ms if event == "rep" else None,
            "projected_min_knee_deg": result.bottom_angle if event in ("rep", "partial") else None,
            "max_normalized_hip_drop": result.hip_drop_ratio if event in ("rep", "partial") else None,
        }


def count_file(trace: Path, exercise: str, variant: str):
    if exercise == "curl" or variant == "stable":
        yield from analyze(trace, exercise)
        return
    engine = SquatCounter(variant)
    with trace.open(encoding="utf-8") as stream:
        for frame in read_trace(stream):
            yield engine.update(frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--exercise", choices=("squat", "curl"), required=True)
    parser.add_argument("--variant", choices=("stable", "knee_only", "fused"), default="fused")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.trace.resolve():
        parser.error("output must be separate from the pose trace")
    rows = list(count_file(args.trace, args.exercise, args.variant))
    if not rows:
        parser.error("pose trace contains no frames")
    with args.output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
