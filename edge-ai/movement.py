"""Optional 2-D movement measurements over an unchanged stable v2 event stream."""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median


_RULES = {
    "squat": (("hip", "knee", "ankle"), ("descending", "bottom", "ascending"), 95.0),
    "curl": (("shoulder", "elbow", "wrist"), ("flexing", "contracted", "extending"), 75.0),
}
_SIDES = ("left", "right")
_MAX_GAP_MS = 200.0
_START_WINDOW_MS = 1100.0
_CONFIDENCE_MIN = .55
_MIN_COVERAGE = .92
_TURN_GAP_MAX_MS = 100.0
_EXTENSION_MIN_DEG = 145.0
_LIMITS = {
    "start_angle_deg": (145, 180), "min_angle_deg": (0, 95), "max_angle_deg": (145, 180),
    "rom_deg": (50, 180), "duration_ms": (0, 12_001), "concentric_ms": (0, 12_001),
    "eccentric_ms": (0, 12_001), "pause_ms": (0, 12_001), "confidence": (.55, 1),
    "rom_mad_deg": (0, 15), "duration_mad_ms": (0, 12_001),
    "concentric_mad_ms": (0, 12_001), "eccentric_mad_ms": (0, 12_001),
}
_MEASUREMENTS = (
    "start_angle_deg", "min_angle_deg", "max_angle_deg", "rom_deg", "duration_ms",
    "concentric_ms", "eccentric_ms", "pause_ms", "confidence",
)
_TREND_METRICS = ("rom_deg", "duration_ms", "concentric_ms", "eccentric_ms")
METHODS = ("counter", "fixed_limb", "contextual", "contextual_attempts", "natural")
_INACTIVE = ("ready", "seeking_start")
_ATTEMPTS = ("partial", "timeout", "too_fast")
_HARD_FAILURES = (
    "camera_view", "camera_view_unverifiable", "multiple_people", "no_person",
    "subject_unverifiable", "invalid_timestamp",
)
_TREND_MESSAGES = {
    "reduced_rom": "Your last two measured reps had less range than your reference. Use your reference range if comfortable.",
    "slower_concentric": "Your last two measured lifting phases were slower than your reference.",
    "slower_eccentric": "Your last two measured lowering phases were slower than your reference.",
    "inconsistent_duration": "Your last three measured rep durations varied more than your reference. Try a steady tempo.",
    "repeated_partial": "Two successive attempts did not complete the required range. Return fully to the starting position.",
    "repeated_short_range": "Two incomplete attempts used less range than your personal reference. Restore a comfortable full range before adding load.",
}
_PARTIAL_MESSAGES = {
    "partial": "The movement returned to the start without completing the required range.",
    "timeout": "The attempt timed out. Return to the extended starting position.",
    "too_fast": "The movement was too brief to confirm a full repetition.",
}
_QUALITY_MESSAGES = {
    "camera_view": "Turn side-on so the camera can measure the movement.",
    "camera_view_unverifiable": "Keep your shoulders and hips in frame so the camera can check the view.",
    "multiple_people": "Keep only the exercising person in frame.",
    "no_person": "Move into frame before starting the repetition.",
    "limb_or_subject_changed": "Keep the same person and measured side in frame throughout the repetition.",
    "unresolved_turnaround": "The joints were not consistently visible while changing direction. Keep the active limb in view.",
}


@dataclass(frozen=True)
class _Sample:
    timestamp: float
    angle: float
    confidence: float
    side: str
    subject: str
    stream: tuple
    contextual_view: bool = False

    @property
    def identity(self):
        return self.side, self.subject, self.stream


def _number(value):
    if type(value) is int:
        return abs(value) <= 2 ** 53
    return type(value) is float and math.isfinite(value)


def _timestamp(row):
    value = row.get("timestamp_ms")
    return value if _number(value) and value >= 0 else None


def _point(raw, name, width, height, confidence_min):
    point = raw.get(name)
    if not isinstance(point, dict):
        return None
    x, y, confidence = (point.get(field) for field in ("x", "y", "confidence"))
    if not all(_number(value) for value in (x, y, confidence)):
        return None
    if 0 <= x < width and 0 <= y < height and confidence_min <= confidence <= 1:
        return x, y, confidence
    return None


def _view_quality(points, width, height):
    torso = {}
    for joint in ("shoulder", "hip"):
        for side in _SIDES:
            torso[side, joint] = _point(points, f"{side}_{joint}", width, height, .35)
    lengths = [
        math.dist(torso[side, "shoulder"][:2], torso[side, "hip"][:2])
        for side in _SIDES if torso[side, "shoulder"] and torso[side, "hip"]
    ]
    spans = [
        math.dist(torso["left", joint][:2], torso["right", joint][:2])
        for joint in ("shoulder", "hip") if torso["left", joint] and torso["right", joint]
    ]
    if not spans or max(lengths, default=0) < 4:
        return "camera_view_unverifiable"
    if max(spans) / max(lengths) > .62:
        return "camera_view"
    return None


def _observe(state, pose, chain, side=None, contextual_view=False):
    timestamp = _timestamp(state)
    if timestamp is None:
        return None, "invalid_timestamp"
    if state.get("reason") in _HARD_FAILURES and not contextual_view:
        return None, state["reason"]
    if pose is None:
        return None, "unmatched_or_duplicate_pose"
    people = pose.get("people")
    if not isinstance(people, list) or not people:
        return None, "no_person"
    if len(people) != 1:
        return None, "multiple_people"
    person = people[0]
    if not isinstance(person, dict) or not isinstance(person.get("person_id"), str) or not person["person_id"]:
        return None, "subject_unverifiable"
    points = person.get("keypoints")
    width, height = pose.get("width"), pose.get("height")
    if not isinstance(points, dict) or not all(_number(value) and value > 0 for value in (width, height)):
        return None, "invalid_pose_geometry"
    counter_side = state.get("side")
    side = counter_side if side is None else side
    if side not in _SIDES or (state.get("phase") == "unavailable" and not contextual_view):
        return None, "missing_limb"
    if contextual_view:
        shoulders = [_point(points, f"{limb}_shoulder", width, height, _CONFIDENCE_MIN)
                     for limb in _SIDES]
        hip = _point(points, f"{side}_hip", width, height, _CONFIDENCE_MIN)
        if not all(shoulders) or not hip:
            return None, "camera_view"
        torso = math.dist(shoulders[_SIDES.index(side)][:2], hip[:2])
        if torso < 4 or math.dist(shoulders[0][:2], shoulders[1][:2]) / torso > .62:
            return None, "camera_view"
    elif view_error := _view_quality(points, width, height):
        return None, view_error
    landmarks = [_point(points, f"{side}_{joint}", width, height, _CONFIDENCE_MIN) for joint in chain]
    if not all(landmarks):
        return None, "low_joint_visibility"
    first, vertex, last = landmarks
    if min(math.dist(first[:2], vertex[:2]), math.dist(last[:2], vertex[:2])) < 4:
        return None, "invalid_pose_geometry"
    ax, ay = first[0] - vertex[0], first[1] - vertex[1]
    bx, by = last[0] - vertex[0], last[1] - vertex[1]
    angle = math.degrees(math.atan2(abs(ax * by - ay * bx), ax * bx + ay * by))
    recorded_angle, recorded_confidence = state.get("raw_angle_deg"), state.get("confidence")
    confidence = min(point[2] for point in landmarks)
    if side == counter_side and not contextual_view and (
        not _number(recorded_angle) or abs(recorded_angle - angle) > 1
        or not _number(recorded_confidence) or abs(recorded_confidence - confidence) > .02
    ):
        return None, "pose_state_mismatch"
    stream = width, height, pose.get("model"), pose.get("backend")
    return _Sample(timestamp, angle, confidence, side, person["person_id"], stream, contextual_view), None


def _lane_observations(states, pose_at, chain, side, bridge, active):
    """Read one anatomical chain. Corroborate an isolated view failure without interpolation."""
    observations = [
        _observe(state, pose_at.get(_timestamp(state)), chain, side)
        if isinstance(state, dict) else (None, "invalid_timestamp")
        for state in states
    ]
    if not bridge:
        return observations
    for index, (left, (_, reason), right) in enumerate(
        zip(observations, observations[1:], observations[2:]), 1
    ):
        if reason != "camera_view" or not left[0] or not right[0]:
            continue
        previous, following = left[0], right[0]
        current = states[index]
        phase = states[index - 1].get("phase")
        if (
            current.get("reason") != "camera_view" or current.get("phase") != "unavailable"
            or phase not in active or phase != states[index + 1].get("phase")
            or previous.identity != following.identity
            or following.timestamp - previous.timestamp > _MAX_GAP_MS
        ):
            continue
        sample, _ = _observe(current, pose_at.get(_timestamp(current)), chain, side, True)
        if not sample or sample.identity != previous.identity:
            continue
        if not previous.timestamp < sample.timestamp < following.timestamp:
            continue
        # A sample may cross the turnaround between its neighbors, but an
        # isolated angular excursion cannot be used to rescue the view.
        lo, hi = sorted((previous.angle, following.angle))
        if lo - 12 <= sample.angle <= hi + 12:
            observations[index] = sample, None
    return observations


def _connected(first, second):
    return first and second and 0 < second.timestamp - first.timestamp <= _MAX_GAP_MS + 1e-5


def _adjacent(samples):
    return [(index, first, second) for index, (first, second) in
            enumerate(zip(samples, samples[1:])) if _connected(first, second)]


def _turn_interval(samples, max_angle):
    pair = min(_adjacent(samples), key=lambda item: max(item[1].angle, item[2].angle), default=None)
    if pair is None:
        return None
    peak_index, first, second = pair
    min_angle = max(first.angle, second.angle)
    if peak_index == 0 or peak_index + 1 == len(samples) - 1 or min_angle >= max_angle:
        return None
    border = min_angle + 8.0
    left, right = peak_index, peak_index + 1
    while left > 0 and _connected(samples[left - 1], samples[left]) and samples[left - 1].angle <= border:
        left -= 1
    while right < len(samples) - 1 and _connected(samples[right], samples[right + 1]) and samples[right + 1].angle <= border:
        right += 1
    if left == 0 or right == len(samples) - 1 or not samples[left - 1] or not samples[right + 1]:
        return None
    return min_angle, samples[left].timestamp, samples[right].timestamp


def _turn_with_soft_gap(observations, max_angle):
    """Use actual bracketing observations around at most one low-confidence frame."""
    samples = [sample for sample, _ in observations]
    eligible = []
    for index, (before, after) in enumerate(zip(samples, samples[2:]), 1):
        if (observations[index][1] == "low_joint_visibility" and before and after
                and after.timestamp - before.timestamp <= _TURN_GAP_MAX_MS + 1e-5
                and before.identity == after.identity and abs(before.angle - after.angle) <= 8.0):
            eligible.append((index, after.timestamp - before.timestamp))
    if len(eligible) != 1:
        return None, None
    index, width = eligible[0]
    return _turn_interval(samples[:index] + samples[index + 1:], max_angle), width


def _rep(exercise, number, start_ms, end_ms, lead, observations, natural=False):
    rep = {
        "rep": number, "start_ms": start_ms, "end_ms": end_ms,
        **dict.fromkeys(_MEASUREMENTS),
        "coverage": 0, "side": None, "status": "withheld", "reason": None,
        "absolute_valid": None, "is_calibration": False, "reference_status": "unavailable",
        "rom_pct_reference": None, "feedback": [],
    }
    samples = [sample for sample, _ in observations]
    valid = [sample for sample in samples if sample]
    coverage = len(valid) / len(samples) if samples else 0
    rep["coverage"] = round(coverage, 3)

    reason = next((reason for _, reason in observations if reason in _HARD_FAILURES), None)
    if valid and any(sample.identity != valid[0].identity for sample in valid):
        reason = reason or "limb_or_subject_changed"
    if start_ms is None or end_ms is None:
        reason = reason or "missing_phase_boundary"
    if len(valid) < 5 or coverage < _MIN_COVERAGE:
        reason = reason or "insufficient_observations"
    if not reason and (not samples[0] or not samples[-1]
                       or any(not _connected(first, second) for first, second in zip(valid, valid[1:]))):
        reason = "observation_gap"
    if reason:
        return _withhold(rep, reason), None

    identity = valid[0].identity
    starts = [
        min(first.angle, second.angle) for _, first, second in _adjacent(lead + samples[:1])
        if first.identity == second.identity == identity
    ]
    if not starts or not _connected(samples[-2], samples[-1]):
        return _withhold(rep, "unconfirmed_angle_endpoint"), None
    start_angle = max(starts)
    return_angle = min(samples[-2].angle, samples[-1].angle)
    max_angle = max(start_angle, return_angle)
    turn = _turn_interval(samples, max_angle)
    if turn is None and natural:
        turn, gap_ms = _turn_with_soft_gap(observations, max_angle)
        if turn is not None:
            rep["turn_gap_bound_ms"] = round(gap_ms, 3)
    if turn is None:
        return _withhold(rep, "unresolved_turnaround"), None
    min_angle, pause_start, pause_end = turn
    outbound = pause_start - start_ms
    returning = end_ms - pause_end
    concentric, eccentric = (returning, outbound) if exercise == "squat" else (outbound, returning)
    rom = max_angle - min_angle
    absolute_valid = (start_angle >= _EXTENSION_MIN_DEG and return_angle >= _EXTENSION_MIN_DEG
                      and min_angle <= _RULES[exercise][2] and rom >= 50)
    values = (start_angle, min_angle, max_angle, rom, end_ms - start_ms, concentric, eccentric,
              pause_end - pause_start, median(sample.confidence for sample in valid))
    rep.update({name: round(value, 3) for name, value in zip(_MEASUREMENTS, values)})
    rep.update(side=identity[0], status="measured", absolute_valid=absolute_valid)
    context_frames = sum(sample.contextual_view for sample in valid)
    if context_frames:
        rep["view_context_frames"] = context_frames
    if not absolute_valid:
        rep["feedback"].append("The counter accepted this rep. The measured range did not meet the reference safeguards.")
    return rep, identity[1]


def _withhold(rep, reason):
    rep["reason"] = reason
    rep["feedback"].append(_QUALITY_MESSAGES.get(
        reason, "Movement metrics are unavailable. Keep the active joints visible for the entire repetition.",
    ))
    return rep


def _mad_key(metric):
    return metric.removesuffix("_deg") + "_mad_deg" if metric.endswith("_deg") else metric.removesuffix("_ms") + "_mad_ms"


def _make_profile(exercise, reference):
    profile = {"schema_version": 1, "exercise": exercise, "side": reference[0]["side"], "samples": len(reference)}
    for metric in _MEASUREMENTS:
        profile[metric] = float(median(rep[metric] for rep in reference))
    for metric in _TREND_METRICS:
        profile[_mad_key(metric)] = float(median(abs(rep[metric] - profile[metric]) for rep in reference))
    return profile


def _valid_profile(profile, exercise):
    if not isinstance(profile, dict) or type(profile.get("schema_version")) is not int or profile["schema_version"] != 1:
        return False
    if (profile.get("exercise") != exercise or profile.get("side") not in _SIDES
            or profile.get("samples") not in (2, 3)):
        return False
    if not all(_number(profile.get(key)) and low <= profile[key] <= high
               for key, (low, high) in _LIMITS.items()):
        return False
    return (profile["min_angle_deg"] <= _RULES[exercise][2]
            and profile["start_angle_deg"] <= profile["max_angle_deg"]
            and profile["rom_deg"] <= profile["max_angle_deg"]
            and all(0 < profile[metric] <= profile["duration_ms"]
                    for metric in ("concentric_ms", "eccentric_ms")))


def _calibration(reps, subjects, exercise, count, profile):
    result = {"status": "disabled", "profile": None, "selected_reps": [], "reason": None}
    if profile is not None:
        if _valid_profile(profile, exercise):
            # Keep only known portable fields, even when loading externally produced JSON.
            keys = ("schema_version", "exercise", "side", "samples", *_LIMITS)
            result.update(status="provided", profile={key: profile[key] for key in keys})
        else:
            result.update(status="invalid_profile", reason="Profile is invalid or belongs to a different exercise.")
        return result
    if count == 0:
        return result

    reference = reps[:count]
    for rep in reference:
        rep.update(is_calibration=True, reference_status="calibration")
    result.update(status="insufficient", selected_reps=[rep["rep"] for rep in reference])
    if len(reference) != count:
        result["reason"] = f"Calibration requires {count} completed reference reps."
    elif not all(rep["absolute_valid"] for rep in reference):
        result["reason"] = "Every calibration rep must have reliable measurements and reach the required range."
    elif len(set(subjects[:count])) != 1 or len({rep["side"] for rep in reference}) != 1:
        result["reason"] = "Calibration requires the same subject and measured limb on every rep."
    else:
        candidate = _make_profile(exercise, reference)
        roms = [rep["rom_deg"] for rep in reference]
        if not _valid_profile(candidate, exercise) or max(roms) - min(roms) > 25:
            result["reason"] = "Calibration ranges varied too much. Repeat with consistent reference reps."
        else:
            result.update(status="ready", profile=candidate, reason=None)
    return result


def _warning(warnings, code, end_ms, rep=None):
    message = _TREND_MESSAGES[code]
    warnings.append({"code": code, "rep": rep, "message": message, "end_ms": end_ms})
    return message


def _compare(subjects, timeline, calibration, warnings, measure_attempts=False, natural=False):
    profile = calibration["profile"]
    subject = subjects[0] if calibration["status"] == "ready" else None
    consecutive, partials = [], 0
    short_attempt_count, short_subject = 0, None
    last_subject = None
    active_trends = set()
    reference_end = max((item["measurement"]["end_ms"] for item in timeline
                         if "event" not in item and item["measurement"]["is_calibration"]
                         and item["measurement"]["end_ms"] is not None), default=0)
    for item in timeline:
        if "event" in item:
            consecutive.clear()
            active_trends.clear()
            last_subject = None
            partials = partials + 1 if item["event"] == "partial" else 0
            if partials == 2 and not natural:
                _warning(warnings, "repeated_partial", item["end_ms"])
            attempt = item.get("attempt")
            observed = attempt.get("measurement") if attempt else None
            if (measure_attempts and profile and observed and observed["status"] == "measured"
                    and (not natural or calibration["status"] == "provided" or item["end_ms"] > reference_end)
                    and (natural or observed["absolute_valid"] is False) and observed["side"] == profile["side"]
                    and (subject is None or item["subject"] == subject)):
                volume = observed["rom_deg"]
                attempt["rom_pct_reference"] = round(100 * volume / profile["rom_deg"], 1)
                floor = max(10., .12 * profile["rom_deg"], 3 * profile["rom_mad_deg"])
                if profile["rom_deg"] - volume >= floor:
                    attempt["feedback"] = (
                        f"Incomplete attempt. Your range was {volume:.1f}° "
                        f"versus a {profile['rom_deg']:.1f}° reference."
                    )
                    if short_subject != item["subject"]:
                        short_attempt_count = 0
                    short_subject = item["subject"]
                    short_attempt_count += 1
                    if short_attempt_count == 2:
                        attempt["feedback"] = _warning(warnings, "repeated_short_range", attempt["end_ms"])
                    continue
            short_attempt_count, short_subject = 0, None
            if partials == 2 and natural:
                _warning(warnings, "repeated_partial", item["end_ms"])
            continue
        rep, measured_subject = item["measurement"], item["subject"]
        partials = 0
        short_attempt_count, short_subject = 0, None
        if rep["is_calibration"] or not profile or rep["status"] != "measured":
            consecutive.clear()
            active_trends.clear()
            continue
        if rep["side"] != profile["side"] or (subject is not None and measured_subject != subject):
            rep.update(reference_status="different_limb_or_subject")
            consecutive.clear()
            active_trends.clear()
            continue
        if measure_attempts and last_subject != measured_subject:
            consecutive.clear()
            active_trends.clear()
        last_subject = measured_subject
        rep.update(reference_status="compared", rom_pct_reference=round(100 * rep["rom_deg"] / profile["rom_deg"], 1))
        consecutive = (consecutive + [rep])[-3:]
        for metric, code, direction, floor, relative in (
            ("rom_deg", "reduced_rom", -1, 10., .12),
            ("concentric_ms", "slower_concentric", 1, 160., .3),
            ("eccentric_ms", "slower_eccentric", 1, 160., .3),
        ):
            threshold = max(floor, relative * profile[metric], 3 * profile[_mad_key(metric)])
            sustained = len(consecutive) >= 2 and all(
                direction * (previous[metric] - profile[metric]) >= threshold for previous in consecutive[-2:]
            )
            if sustained:
                if not natural or code not in active_trends:
                    rep["feedback"].append(_warning(warnings, code, rep["end_ms"], rep["rep"]))
                active_trends.add(code)
            else:
                active_trends.discard(code)
        if len(consecutive) == 3:
            metric = "duration_ms"
            deviations = [previous[metric] - profile[metric] for previous in consecutive]
            threshold = max(350, .25 * profile[metric], 3 * profile[_mad_key(metric)])
            if min(deviations) < -threshold / 2 and max(deviations) > threshold / 2:
                rep["feedback"].append(_warning(warnings, "inconsistent_duration", rep["end_ms"], rep["rep"]))


def analyze_session(poses, states, exercise, calibration_count=3, profile=None, *, method="counter") -> dict:
    """Measure v2 accepted events using source-clock pose and FSM observations.

    Use 0 to omit calibration, or 2/3 to reserve the initial accepted reps.
    Pass a previously exported profile to compare a separate recording. The
    upstream FSM retains sole authority over accepted counts and partial attempts.
    """
    if exercise not in _RULES:
        raise ValueError("exercise must be 'squat' or 'curl'")
    if type(calibration_count) is not int or calibration_count not in (0, 2, 3):
        raise ValueError("calibration_count must be 0, 2 or 3")
    if method not in METHODS:
        raise ValueError("Unknown coaching measurement method")
    chain, active, _ = _RULES[exercise]
    pose_at = {}
    for pose in poses:
        if isinstance(pose, dict):
            timestamp = _timestamp(pose)
            if timestamp is not None:
                pose_at[timestamp] = None if timestamp in pose_at else pose

    if method == "counter":
        return _measure_session(states, pose_at, chain, active, exercise, calibration_count, profile)

    # Score the reference prefix only. A subsequent workout can never choose
    # the limb which gives it the largest range or avoids a coaching warning.
    states = list(states)
    sides = (profile["side"],) if _valid_profile(profile, exercise) else _SIDES
    candidates = []
    for side in sides:
        lane = _lane_observations(states, pose_at, chain, side, method != "fixed_limb", active)
        candidate = _measure_session(states, pose_at, chain, active, exercise,
                                     calibration_count, profile, lane,
                                     measure_attempts=method in ("contextual_attempts", "natural"),
                                     natural=method == "natural")
        candidate.update(measurement_method=method, measurement_side=side)
        candidates.append(candidate)
    return max(candidates, key=lambda result: _prefix_quality(result, calibration_count or 1))


def _prefix_quality(result, limit):
    prefix = result["reps"][:limit]
    return (
        result["calibration"]["status"] == "ready",
        sum(rep["absolute_valid"] is True for rep in prefix),
        sum(rep["status"] == "measured" for rep in prefix),
        sum(rep["coverage"] for rep in prefix),
        sum(rep["confidence"] or 0 for rep in prefix),
    )


def _measure_session(states, pose_at, chain, active, exercise, calibration_count, profile,
                     lane=None, measure_attempts=False, natural=False):
    reps, subjects, attempts, timeline, warnings = [], [], [], [], []
    ready, observations, start_ms, previous_ms = [], [], None, None
    count = 0
    for index, state in enumerate(states):
        if not isinstance(state, dict):
            if observations:
                observations.append((None, "invalid_timestamp"))
            ready.clear()
            continue
        if state.get("exercise", exercise) != exercise:
            raise ValueError("analyze each exercise segment separately")
        timestamp = _timestamp(state)
        ordered = timestamp is not None and (previous_ms is None or timestamp > previous_ms)
        if not ordered:
            sample, reason = None, "invalid_timestamp"
        elif lane is not None:
            sample, reason = lane[index]
        else:
            sample, reason = _observe(state, pose_at.get(timestamp), chain)
        if ordered:
            previous_ms = timestamp
        phase, event = state.get("phase"), state.get("event")
        reported = state.get("reps")
        if type(reported) is int and reported >= count:
            count = reported
        if not observations and phase in active:
            start_ms = timestamp if ordered else None
            ready = [previous for previous in ready if previous and start_ms is not None
                     and start_ms - previous.timestamp <= _START_WINDOW_MS]
        if (observations or phase in active) and event != "rep":
            observations.append((sample, reason))

        if event == "rep" and state.get("counted") is True:
            number = reported if type(reported) is int and reported > 0 else len(reps) + 1
            if not reps or number > reps[-1]["rep"]:
                if not ordered or phase not in _INACTIVE:
                    sample, reason = None, "invalid_timestamp" if not ordered else "missing_phase_boundary"
                observations.append((sample, reason))
                rep, subject = _rep(exercise, number, start_ms, timestamp if ordered else None,
                                    ready, observations, natural)
                reps.append(rep)
                subjects.append(subject)
                timeline.append({"measurement": rep, "subject": subject})
            observations, start_ms, ready = [], None, []
        elif event in _ATTEMPTS:
            attempt = {"event": event, "start_ms": start_ms, "end_ms": timestamp if ordered else None,
                       "feedback": _PARTIAL_MESSAGES[event]}
            attempts.append(attempt)
            if measure_attempts and event == "partial" and phase == "ready":
                measurement, person = _rep(exercise, None, start_ms, attempt["end_ms"], ready, observations, natural)
                keys = ("status", "reason", "side", "rom_deg", "min_angle_deg", "coverage", "absolute_valid")
                if natural:
                    keys += ("concentric_ms", "eccentric_ms", "pause_ms", "confidence")
                attempt["measurement"] = {
                    key: measurement[key] for key in keys
                }
                timeline.append({**attempt, "attempt": attempt, "subject": person})
            else:
                timeline.append(attempt)
            observations, start_ms, ready = [], None, []
        elif phase in _INACTIVE:
            if observations:
                timeline.append({"event": "interrupted"})
            observations, start_ms = [], None
            if phase == "seeking_start" or not sample:
                ready.clear()
        # The terminal accepted frame is also a candidate starting observation.
        if phase == "ready" and sample:
            cutoff = timestamp - _START_WINDOW_MS
            ready = [previous for previous in ready if previous.timestamp >= cutoff]
            ready.append(sample)

    calibration = _calibration(reps, subjects, exercise, calibration_count, profile)
    _compare(subjects, timeline, calibration, warnings, measure_attempts, natural)
    return {"schema_version": 1, "exercise": exercise, "count": count, "calibration": calibration,
            "reps": reps, "attempts": attempts, "warnings": warnings}
