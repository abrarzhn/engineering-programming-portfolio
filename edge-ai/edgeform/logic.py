"""Confidence-aware, timestamped repetition counting over 2-D pose."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

from .schema import Frame, Keypoint, Person


_RULES = {
    "squat": (("hip", "knee", "ankle"), "descending", "bottom", "ascending",
              "Possible shallow depth from this view."),
    "curl": (("shoulder", "elbow", "wrist"), "flexing", "contracted", "extending",
             "Possible incomplete curl range from this view."),
}


@dataclass(frozen=True)
class Config:
    """Angle endpoints are in degrees. Timing uses the source video clock."""
    squat_top_deg: float = 155
    squat_bottom_deg: float = 90
    curl_top_deg: float = 155
    curl_bottom_deg: float = 70
    hysteresis_deg: float = 10
    confidence_min: float = 0.35
    smoothing_ms: float = 85
    start_hold_ms: float = 100
    bottom_hold_ms: float = 100
    return_hold_ms: float = 100
    min_hold_samples: int = 2
    max_dwell_gap_ms: float = 135
    max_gap_ms: float = 200
    view_gap_ms: float = 150
    min_rep_ms: float = 450
    max_rep_ms: float = 12_000
    cooldown_ms: float = 250
    max_view_ratio: float = 0.62
    max_anchor_jump_ratio: float = 1.35
    min_segment_px: float = 4
    # v2.1 options. Zero disables each one, so the default stays identical to v2.
    # return_margin_deg: a rep may finish once the angle is back within this many
    # degrees of the person's own starting extension, even below *_top_deg.
    return_margin_deg: float = 0
    # dropout_ms: brief detector dropouts (no person / two boxes / new track ID)
    # no shorter than this keep the cycle instead of resetting it.
    dropout_ms: float = 0
    # view_mode 1: measure knee/elbow angles on 3D joints lifted from the 2D pose
    # (edgeform.lift3d, poses3d.jsonl next to the trace) instead of on the flat
    # image, so frontal and diagonal cameras work. The side-view guard is skipped.
    # view_mode 2: automatic. 2D angles while the camera is side-on (most
    # accurate there), 3D angles while it is frontal.
    view_mode: int = 0
    # Endpoints for 3D angles. Monocular lifting under-reads knee flexion toward
    # the camera and straight arms read ~140 deg, so 3D needs its own endpoints.
    squat_top3d_deg: float = 160
    squat_bottom3d_deg: float = 138
    curl_top3d_deg: float = 130
    curl_bottom3d_deg: float = 80
    # Consecutive frames of the other view before auto mode switches signal.
    view_switch_frames: int = 5
    # curl_arm: 0 = automatic, 1 = arm on the viewer's left, 2 = viewer's right.
    curl_arm: int = 0

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{field.name} must be finite and nonnegative")
        for exercise in _RULES:
            top = getattr(self, f"{exercise}_top_deg")
            bottom = getattr(self, f"{exercise}_bottom_deg")
            if not 0 < bottom < top <= 180 or bottom + 2 * self.hysteresis_deg >= top:
                raise ValueError(f"{exercise} requires separated, ordered endpoints within (0, 180]")
        if not 0 < self.confidence_min <= 1 or not 0 < self.max_view_ratio <= 1:
            raise ValueError("confidence_min and max_view_ratio must be in (0, 1]")
        if not 0 < self.max_dwell_gap_ms <= self.max_gap_ms:
            raise ValueError("max_dwell_gap_ms must be positive and ≤ max_gap_ms")
        if self.view_gap_ms > self.max_gap_ms:
            raise ValueError("view_gap_ms must not exceed max_gap_ms")
        if self.dropout_ms > self.max_gap_ms:
            raise ValueError("dropout_ms must not exceed max_gap_ms")
        if type(self.min_hold_samples) is not int or self.min_hold_samples < 1:
            raise ValueError("min_hold_samples must be a positive integer")
        if not 0 <= self.min_rep_ms < self.max_rep_ms:
            raise ValueError("min_rep_ms must be less than max_rep_ms")
        if self.view_mode not in (0, 1, 2) or self.curl_arm not in (0, 1, 2):
            raise ValueError("view_mode must be 0, 1 or 2 and curl_arm 0, 1 or 2")
        for exercise in _RULES:
            top = getattr(self, f"{exercise}_top3d_deg")
            bottom = getattr(self, f"{exercise}_bottom3d_deg")
            if not 0 < bottom < top <= 180 or bottom + 2 * self.hysteresis_deg >= top:
                raise ValueError(f"{exercise} 3D endpoints must be separated and ordered")
        if self.max_anchor_jump_ratio == 0 or self.min_segment_px == 0:
            raise ValueError("tracking and limb minima must be positive")


def _distance(first: Keypoint, second: Keypoint) -> float:
    return math.hypot(first.x - second.x, first.y - second.y)


def _angle(first: Keypoint, vertex: Keypoint, last: Keypoint) -> float:
    ax, ay = first.x - vertex.x, first.y - vertex.y
    bx, by = last.x - vertex.x, last.y - vertex.y
    return math.degrees(math.atan2(abs(ax * by - ay * bx), ax * bx + ay * by))


# H3.6M joint indices (edgeform.lift3d.H36M): (first, vertex, last) per side.
_CHAIN3D = {
    "squat": {"left": (4, 5, 6), "right": (1, 2, 3)},
    "curl": {"left": (11, 12, 13), "right": (14, 15, 16)},
}


def _angle3d(joints, chain) -> float:
    (ax, ay, az), (vx, vy, vz), (bx, by, bz) = (joints[index] for index in chain)
    a = (ax - vx, ay - vy, az - vz)
    b = (bx - vx, by - vy, bz - vz)
    dot = sum(p * q for p, q in zip(a, b))
    cross = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    return math.degrees(math.atan2(math.sqrt(sum(c * c for c in cross)), dot))


@dataclass(frozen=True)
class _Observation:
    side: str
    angle: float
    confidence: float
    anchor: Keypoint
    scale: float


class Analyzer:
    """Replay strictly ordered frames from a single, fixed, side-view camera.

    Both exercises use the same endpoint FSM. A tightly sustained lower
    endpoint and a sustained return to extension are required for a count.
    """

    def __init__(self, exercise: str, config: Config | dict | None = None):
        self.config = Config(**config) if isinstance(config, dict) else config
        if self.config is None:
            self.config = Config()
        if not isinstance(self.config, Config):
            raise ValueError("config must be a Config or a mapping of its fields")
        self.switch_exercise(exercise)

    def switch_exercise(self, exercise: str) -> None:
        """Begin a fresh set. The input timebase can also restart."""
        if exercise not in _RULES:
            raise ValueError("exercise must be 'squat' or 'curl'")
        self.exercise = exercise
        self._use3d = self.config.view_mode == 1
        self._view_votes = 0
        self._joints3d = None
        self._set_endpoints()
        self.reps = 0
        self._last_timestamp = None
        self._cooldown_until = 0.0
        self._stream = None
        self._reset_tracking()

    def _set_endpoints(self) -> None:
        suffix = "3d_deg" if self._use3d else "_deg"
        self.top = getattr(self.config, f"{self.exercise}_top{suffix}")
        self.bottom = getattr(self.config, f"{self.exercise}_bottom{suffix}")

    def _choose_signal(self, frontal: bool) -> None:
        """Auto mode: switch between 2D and 3D angles after a sustained view change."""
        if self.config.view_mode != 2 or frontal == self._use3d:
            self._view_votes = 0
            return
        self._view_votes += 1
        # Only switch between repetitions so a view flicker cannot discard a rep.
        if self._state in ("seeking_start", "ready") and self._view_votes >= self.config.view_switch_frames:
            self._use3d, self._view_votes = frontal, 0
            self._set_endpoints()
            # Angles from the two signals are not comparable mid-rep.
            self._ema = None
            self._previous = None
            self._reset_cycle()

    def _reset_tracking(self) -> None:
        self._person_id = None
        self._previous = None
        self._last_valid = None
        self._ema = None
        self._view_paused = False
        self._better_side = None
        self._reset_cycle()

    def _reset_cycle(self) -> None:
        self._state = "seeking_start"
        self._started = None
        self._candidate = None
        self._reference_angle = None
        self._attempt_start = None
        self._form_pair = None
        self._form_min = None
        self._form_status = None

    def _usable(self, point: Keypoint | None, frame: Frame) -> bool:
        return (
            point is not None and point.confidence >= self.config.confidence_min
            and 0 <= point.x < frame.width and 0 <= point.y < frame.height
        )

    def _observe(self, frame: Frame, person: Person) -> tuple[_Observation | None, str | None]:
        points = {name: value for name, value in person.keypoints.items() if self._usable(value, frame)}
        chain = _RULES[self.exercise][0]
        torsos = {}
        for side in ("left", "right"):
            shoulder, hip = points.get(f"{side}_shoulder"), points.get(f"{side}_hip")
            if shoulder is not None and hip is not None:
                length = _distance(shoulder, hip)
                if length >= self.config.min_segment_px:
                    torsos[side] = length

        torso_scale = max(torsos.values(), default=0.0)
        widths = []
        for kind in ("shoulder", "hip"):
            left, right = points.get(f"left_{kind}"), points.get(f"right_{kind}")
            if left is not None and right is not None:
                widths.append(_distance(left, right))
        frontal = bool(torso_scale and widths and max(widths) / torso_scale > self.config.max_view_ratio)
        self._choose_signal(frontal)
        if self.config.view_mode == 0 and frontal:
            return None, "camera_view"

        choices = {}
        for side in ("left", "right"):
            first, vertex, last = (points.get(f"{side}_{joint}") for joint in chain)
            if first is None or vertex is None or last is None:
                continue
            upper, lower = _distance(first, vertex), _distance(last, vertex)
            if min(upper, lower) < self.config.min_segment_px:
                continue
            angle = _angle(first, vertex, last)
            if self._use3d:
                if self._joints3d is None:
                    continue
                angle = _angle3d(self._joints3d, _CHAIN3D[self.exercise][side])
            choices[side] = _Observation(
                side, angle,
                min(first.confidence, vertex.confidence, last.confidence),
                points.get(f"{side}_hip", vertex), torsos.get(side, upper + lower),
            )
        if not choices:
            return None, "missing_joints"
        if self.exercise == "curl" and self.config.curl_arm:
            # Pick the arm by screen position, which survives left/right label swaps.
            shoulders = {side: points[f"{side}_shoulder"].x for side in choices}
            if len(shoulders) == 2:
                ordered = sorted(shoulders, key=shoulders.get)
                wanted = ordered[0] if self.config.curl_arm == 1 else ordered[1]
            else:
                (wanted,) = shoulders
                centre = sum(point.x for point in points.values()) / len(points)
                if (shoulders[wanted] < centre) != (self.config.curl_arm == 1):
                    return None, "missing_joints"
            return choices[wanted], None
        best = max(choices.values(), key=lambda option: option.confidence)
        if self._previous is None:
            return best, None
        current = choices.get(self._previous.side)
        # Mid-cycle side switching could combine different limbs into a rep.
        if (self._state == "ready" and current and best.side != current.side
                and current.angle >= self.top and best.angle >= self.top
                and best.confidence >= current.confidence + .14):
            previous = self._better_side
            if not previous or previous[0] != best.side:
                self._better_side = (best.side, frame.timestamp_ms)
            elif frame.timestamp_ms - previous[1] >= 150:
                self._better_side = None
                self._ema = None
                self._form_pair = None
                self._reference_angle = None
                return best, None
        else:
            self._better_side = None
        return (current, None) if current else (None, "missing_joints")

    def _form(self, observation):
        if observation is None or self._form_min is None or self._attempt_start is None:
            return None
        if self.exercise == "squat":
            kind, value = "squat_depth", self._form_min
        else:
            kind = "curl_excursion"
            value = max(0., self._attempt_start - self._form_min)
        return {"kind": kind, "value_deg": round(value, 1), "status": self._form_status}

    def _track_form(self, timestamp, previous_phase, event):
        active = ("outbound", "endpoint", "returning")
        if previous_phase == "ready" and self._state in active:
            self._attempt_start = self._reference_angle
            self._form_pair, self._form_min = None, None
            self._form_status = "in_progress"
        if previous_phase in active or self._state in active:
            if self._form_pair and timestamp - self._form_pair[0] <= self.config.max_dwell_gap_ms:
                # A reported minimum must be supported by two measured angles.
                level = max(self._ema, self._form_pair[1])
                if self._form_min is None or level < self._form_min:
                    self._form_min = level
            self._form_pair = (timestamp, self._ema)
            if event in ("rep", "partial"):
                self._form_status = "last_rep" if event == "rep" else "last_attempt"
            elif event in ("timeout", "too_fast"):
                self._form_min = None
        if self._state == "ready" and self._ema >= self.top:
            if previous_phase != "ready" or self._reference_angle is None:
                self._reference_angle = self._ema
            else:
                self._reference_angle = max(self._reference_angle, self._ema)

    def _result(
        self, timestamp: float, phase: str, feedback: str, *,
        observation: _Observation | None = None, event: str | None = None, reason: str | None = None,
    ) -> dict:
        return {
            "timestamp_ms": timestamp,
            "exercise": self.exercise,
            "phase": phase,
            "reps": self.reps,
            "angle_deg": None if observation is None else round(self._ema, 2),
            "raw_angle_deg": None if observation is None else round(observation.angle, 2),
            "feedback": feedback,
            "side": None if observation is None else observation.side,
            "confidence": None if observation is None else round(observation.confidence, 4),
            "counted": event == "rep",
            "event": event,
            "reason": reason,
            "form": self._form(observation),
            **({"signal": "3d" if self._use3d else "2d"} if self.config.view_mode else {}),
        }

    def _unavailable(self, timestamp: float, reason: str) -> dict:
        feedback = {
            "no_person": "Bring one person fully into the frame.",
            "multiple_people": "Keep only one person in the frame.",
            "camera_view": "Cannot assess reliably. Turn side-on to the camera.",
            "missing_joints": "Cannot assess reliably. Keep the active joints in frame.",
        }[reason]
        self._candidate = None
        self._better_side = None
        self._form_pair = None
        if reason == "camera_view" and self._last_valid is not None and self.config.view_gap_ms:
            self._view_paused = True
        elif reason == "missing_joints":
            self._ema = None
        else:
            self._reset_tracking()
        return self._result(timestamp, "unavailable", feedback, reason=reason)

    def _held(self, endpoint: str, condition: bool, timestamp: float, hold_ms: float) -> bool:
        if not condition:
            self._candidate = None
            return False
        candidate, start, previous, count = self._candidate or (endpoint, timestamp, timestamp, 0)
        if candidate != endpoint or timestamp - previous > self.config.max_dwell_gap_ms:
            start, count = timestamp, 0
        count += 1
        if timestamp - start >= hold_ms and count >= self.config.min_hold_samples:
            self._candidate = None
            return True
        self._candidate = (endpoint, start, timestamp, count)
        return False

    def _return_level(self) -> float:
        """Angle that counts as back at the start for completing a rep."""
        margin = self.config.return_margin_deg
        if not margin or self._reference_angle is None:
            return self.top
        floor = self.bottom + 2 * self.config.hysteresis_deg
        return max(floor, min(self.top, self._reference_angle - margin))

    def _advance(self, timestamp: float, angle: float) -> str | None:
        config = self.config
        high, low = angle >= self.top, angle <= self.bottom
        returned = angle >= self._return_level()
        if self._started is not None and timestamp - self._started > config.max_rep_ms:
            self._reset_cycle()
            return "timeout"

        if self._state == "seeking_start":
            if self._held("high", high, timestamp, config.start_hold_ms):
                self._state = "ready"
        elif self._state == "ready":
            if angle < self.top - config.hysteresis_deg:
                if timestamp < self._cooldown_until:
                    # v2 discards the cycle. With adaptive return, wait out the
                    # cooldown instead so back-to-back reps are not lost.
                    if not config.return_margin_deg:
                        self._reset_cycle()
                else:
                    self._state, self._started = "outbound", timestamp
                    if self._held("low", low, timestamp, config.bottom_hold_ms):
                        self._state = "endpoint"
        elif self._state == "outbound":
            # A single endpoint candidate exists at a time. Distinguish high
            # and low holds so a frame jump cannot transfer accumulated dwell.
            if high:
                if self._held("high", True, timestamp, config.return_hold_ms):
                    self._state, self._started = "ready", None
                    return "partial"
            elif low:
                if self._held("low", True, timestamp, config.bottom_hold_ms):
                    self._state = "endpoint"
            else:
                self._candidate = None
        elif self._state == "returning" and low:
            # A bounce within the same excursion never creates a new rep.
            self._state = "endpoint"
            self._candidate = None
        elif self._state == "returning" or angle >= self.bottom + config.hysteresis_deg:
            self._state = "returning"
            if self._held("high", returned, timestamp, config.return_hold_ms):
                elapsed = timestamp - self._started
                self._state, self._started = "ready", None
                if elapsed < config.min_rep_ms:
                    return "too_fast"
                self.reps += 1
                self._cooldown_until = timestamp + config.cooldown_ms
                return "rep"
        return None

    def update(self, frame: Frame, joints3d=None) -> dict:
        """joints3d: H3.6M 17x3 joints for this frame (required when view_mode is 1)."""
        self._joints3d = joints3d
        timestamp = frame.timestamp_ms
        if self._last_timestamp is not None and timestamp <= self._last_timestamp:
            raise ValueError("Frame timestamp_ms must increase strictly")
        self._last_timestamp = timestamp

        stream = (frame.width, frame.height, frame.model, frame.backend)
        if stream != self._stream or (
            self._last_valid is not None and timestamp - self._last_valid > (
                self.config.view_gap_ms if self._view_paused else self.config.max_gap_ms
            ) + 1e-5
        ):
            self._reset_tracking()
        self._stream = stream

        brief = (self.config.dropout_ms and self._last_valid is not None
                 and timestamp - self._last_valid <= self.config.dropout_ms)
        if len(frame.people) != 1:
            reason = "multiple_people" if frame.people else "no_person"
            if brief:
                # Keep the cycle; the gap check above still resets longer losses.
                return self._result(timestamp, "unavailable", "Tracking briefly lost.", reason=reason)
            return self._unavailable(timestamp, reason)
        person = frame.people[0]
        if self._person_id is not None and person.person_id != self._person_id:
            # A new track ID right after a brief dropout is accepted only if the
            # body anchor stays continuous (anchor-jump check below).
            if not brief and not (self.config.dropout_ms and self._last_valid is not None
                                  and timestamp - self._last_valid <= self.config.max_gap_ms):
                self._reset_tracking()

        observation, reason = self._observe(frame, person)
        if observation is None:
            return self._unavailable(timestamp, reason)
        previous = self._previous
        if previous is not None and _distance(observation.anchor, previous.anchor) > (
            self.config.max_anchor_jump_ratio * max(observation.scale, previous.scale)
        ):
            self._reset_tracking()

        self._previous, self._person_id = observation, person.person_id
        self._view_paused = False
        previous_phase = self._state

        if self._ema is None or self.config.smoothing_ms == 0:
            self._ema = observation.angle
        else:
            elapsed = timestamp - self._last_valid
            gain = -math.expm1(-elapsed / self.config.smoothing_ms)
            self._ema += gain * (observation.angle - self._ema)
        self._last_valid = timestamp

        event = self._advance(timestamp, self._ema)
        self._track_form(timestamp, previous_phase, event)
        _, outbound, endpoint, returning, partial_note = _RULES[self.exercise]
        phase = {
            "outbound": outbound, "endpoint": endpoint, "returning": returning,
        }.get(self._state, self._state)
        feedback = {
            "seeking_start": "Hold the extended starting position.",
            "ready": "Ready.",
            "outbound": "Moving through the range.",
            "endpoint": "Range reached. Return to the starting position.",
            "returning": "Return to the extended starting position.",
        }[self._state]
        if event:
            feedback = {
                "partial": partial_note, "timeout": "Cycle expired. Re-establish the starting position.",
                "too_fast": "Movement was too brief to confirm.", "rep": "Repetition counted.",
            }[event]
        return self._result(timestamp, phase, feedback, observation=observation, event=event)
