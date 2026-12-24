"""Controlled trace-level tests. These fixtures do not represent Pi video runs."""

import json
from math import cos, radians, sin
import unittest

from movement import analyze_session


PHASES = {
    "squat": ("descending", "bottom", "ascending"),
    "curl": ("flexing", "contracted", "extending"),
}


def synthetic_trace(exercise="curl", minima=(45, 46, 44, 46, 45), *,
                    slow_reps=(), events=None):
    poses, states = [], []
    timestamp = 0
    count = 0
    outbound, endpoint, returning = PHASES[exercise]
    for number, low in enumerate(minima, 1):
        event = events[number - 1] if events else "rep"
        step = 160 if number in slow_reps else 90
        sequence = [
            ("ready", 170), ("ready", 168), ("ready", 160),
            (outbound, 140), (outbound, 102), (outbound, low + 15),
            (endpoint, low + 1), (endpoint, low), (endpoint, low + 2),
            (returning, low + 14), (returning, 117), (returning, 143),
            (returning, 163), ("ready", 168),
        ]
        for slot, (phase, angle) in enumerate(sequence):
            keypoints = {}
            for side, x in (("left", 150), ("right", 164)):
                vertex_y = 150
                coordinates = {
                    "shoulder": (x, 40 if exercise == "squat" else 90),
                    "hip": (x, 90 if exercise == "squat" else 240),
                    "knee" if exercise == "squat" else "elbow": (x, vertex_y),
                    "ankle" if exercise == "squat" else "wrist": (
                        x + 60 * sin(radians(angle)), vertex_y - 60 * cos(radians(angle))
                    ),
                }
                keypoints.update({
                    f"{side}_{joint}": {"x": px, "y": py, "confidence": .92}
                    for joint, (px, py) in coordinates.items()
                })
            current_event = event if slot == len(sequence) - 1 else None
            count += current_event == "rep"
            poses.append({
                "timestamp_ms": timestamp, "width": 400, "height": 400,
                "model": "synthetic", "backend": "synthetic",
                "people": [{"person_id": "fixture", "keypoints": keypoints}],
            })
            states.append({
                "timestamp_ms": timestamp, "phase": phase, "side": "left",
                "event": current_event, "reps": count, "counted": current_event == "rep",
                "reason": None, "confidence": .92, "raw_angle_deg": angle, "angle_deg": angle,
                "exercise": exercise,
            })
            timestamp += step
    return poses, states


class MovementTests(unittest.TestCase):
    def test_equal_workout_uses_frozen_reference_without_false_warnings(self):
        poses, states = synthetic_trace()
        session = analyze_session(poses, states, "curl")
        self.assertEqual(session["count"], 5)
        self.assertEqual(session["calibration"]["status"], "ready")
        self.assertEqual(session["calibration"]["selected_reps"], [1, 2, 3])
        self.assertTrue(all(rep["is_calibration"] for rep in session["reps"][:3]))
        self.assertTrue(all(rep["absolute_valid"] for rep in session["reps"]))
        self.assertTrue(all(rep["rom_pct_reference"] is None for rep in session["reps"][:3]))
        self.assertTrue(all(97 <= rep["rom_pct_reference"] <= 103 for rep in session["reps"][3:]))
        self.assertEqual(session["warnings"], [])
        json.dumps(session, allow_nan=False)

    def test_shallower_and_slower_need_two_comparable_reps(self):
        poses, states = synthetic_trace(minima=(45, 46, 44, 68, 69), slow_reps=(4, 5))
        session = analyze_session(poses, states, "curl")
        self.assertFalse(session["reps"][3]["feedback"])
        self.assertEqual({item["code"] for item in session["warnings"]},
                         {"reduced_rom", "slower_concentric", "slower_eccentric"})
        self.assertTrue(all(item["rep"] == 5 for item in session["warnings"]))
        self.assertTrue(session["reps"][4]["absolute_valid"])

    def test_natural_variation_and_an_isolated_outlier_do_not_trigger_trend(self):
        poses, states = synthetic_trace(minima=(43, 48, 46, 68, 47, 69))
        session = analyze_session(poses, states, "curl")
        self.assertEqual(session["calibration"]["status"], "ready")
        self.assertEqual(session["warnings"], [])

    def test_a_single_geometrically_valid_pose_spike_cannot_define_rom(self):
        poses, states = synthetic_trace(minima=(45,))
        previous = analyze_session(poses, states, "curl", calibration_count=0)
        wrist = poses[7]["people"][0]["keypoints"]["left_wrist"]
        wrist.update(x=150 + 60 * sin(radians(2)), y=150 - 60 * cos(radians(2)))
        states[7].update(angle_deg=2, raw_angle_deg=2)
        spiked = analyze_session(poses, states, "curl", calibration_count=0)
        self.assertEqual(previous["reps"][0]["rom_deg"], spiked["reps"][0]["rom_deg"])

    def test_separate_reference_workout_and_incompatible_profile(self):
        poses, states = synthetic_trace(minima=(64, 66), exercise="squat")
        result = analyze_session(poses, states, "squat", calibration_count=2)
        profile = result["calibration"]["profile"]
        self.assertIsNotNone(profile)
        poses, states = synthetic_trace(minima=(68, 66), exercise="squat")
        result = analyze_session(poses, states, "squat", profile=profile)
        self.assertEqual(result["calibration"]["status"], "provided")
        self.assertTrue(all(not rep["is_calibration"] for rep in result["reps"]))
        self.assertTrue(all(rep["rom_pct_reference"] is not None for rep in result["reps"]))
        poses, states = synthetic_trace(minima=(45, 46))
        result = analyze_session(poses, states, "curl", profile=profile)
        self.assertEqual(result["calibration"]["status"], "invalid_profile")
        self.assertTrue(all(rep["rom_pct_reference"] is None for rep in result["reps"]))

    def test_unrepresentative_reference_is_withheld_without_later_reps_replacing_it(self):
        poses, states = synthetic_trace(minima=(45, 100, 44, 46, 44))
        result = analyze_session(poses, states, "curl", calibration_count=2)
        self.assertEqual(result["count"], 5)
        self.assertEqual(result["calibration"]["status"], "insufficient")
        self.assertIsNone(result["calibration"]["profile"])
        self.assertFalse(result["reps"][1]["absolute_valid"])
        self.assertIsNone(result["reps"][-1]["rom_pct_reference"])

    def test_lost_camera_view_subject_change_and_unsupported_timing(self):
        poses, states = synthetic_trace()
        states[7].update(phase="unavailable", reason="camera_view", side=None)
        poses[21]["people"][0]["person_id"] = "another-subject"
        for index in (33, 34, 35):
            poses[index]["people"][0]["keypoints"]["left_wrist"]["confidence"] = .2
        result = analyze_session(poses, states, "curl", calibration_count=3)
        self.assertEqual(result["count"], 5)
        self.assertEqual(result["calibration"]["status"], "insufficient")
        self.assertEqual([rep["status"] for rep in result["reps"][:3]], ["withheld"] * 3)
        self.assertTrue(all(rep["duration_ms"] is None for rep in result["reps"][:3]))
        self.assertEqual(result["reps"][3]["status"], "measured")

    def test_missing_duplicate_and_corrupt_observations_are_not_invented(self):
        poses, states = synthetic_trace(minima=(45, 46, 44))
        poses.pop(7)
        duplicate = dict(poses[20])
        poses.append(duplicate)
        states[35]["raw_angle_deg"] = float("nan")
        result = analyze_session(poses, states, "curl")
        self.assertEqual(result["count"], 3)
        self.assertNotEqual(result["calibration"]["status"], "ready")
        self.assertIn("withheld", [rep["status"] for rep in result["reps"]])
        json.dumps(result, allow_nan=False)

    def test_calibration_refuses_to_pool_multiple_subjects(self):
        poses, states = synthetic_trace(minima=(45, 46, 44))
        for pose in poses[14:]:
            pose["people"][0]["person_id"] = "second"
        result = analyze_session(poses, states, "curl", calibration_count=2)
        self.assertTrue(all(row["status"] == "measured" for row in result["reps"]))
        self.assertEqual(result["calibration"]["status"], "insufficient")

    def test_corrupt_extreme_numeric_fields_do_not_crash_replay(self):
        poses, states = synthetic_trace(minima=(45, 46, 44))
        poses[7]["timestamp_ms"] = 10 ** 400
        result = analyze_session(poses, states, "curl")
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["reps"][0]["status"], "withheld")

    def test_partial_attempts_report_without_counting(self):
        poses, states = synthetic_trace(minima=(45, 88, 87, 44),
                                        events=("rep", "partial", "partial", "rep"))
        result = analyze_session(poses, states, "curl", calibration_count=0)
        self.assertEqual(result["count"], 2)
        self.assertEqual([attempt["event"] for attempt in result["attempts"]], ["partial"] * 2)
        self.assertEqual(result["warnings"][0]["code"], "repeated_partial")
        self.assertEqual(result["calibration"]["status"], "disabled")

    def test_phase_duration_uses_source_clock(self):
        poses, states = synthetic_trace(exercise="squat", minima=(65,))
        for pose, state in zip(poses, states):
            timestamp = pose["timestamp_ms"]
            pose["timestamp_ms"] = state["timestamp_ms"] = timestamp * 1.25 + 14
        session = analyze_session(poses, states, "squat", calibration_count=0)
        rep = session["reps"][0]
        self.assertEqual(rep["duration_ms"], 1125.0)
        self.assertEqual(rep["concentric_ms"] + rep["eccentric_ms"] + rep["pause_ms"],
                         rep["duration_ms"])

    def test_natural_measurement_brackets_one_soft_turnaround_gap(self):
        poses, states = synthetic_trace(exercise="squat", minima=(65,))
        for pose, state in zip(poses, states):
            pose["timestamp_ms"] = state["timestamp_ms"] = pose["timestamp_ms"] * 4 / 9
        for side in ("left", "right"):
            poses[8]["people"][0]["keypoints"][f"{side}_ankle"]["confidence"] = .30
            ankle = poses[9]["people"][0]["keypoints"][f"{side}_ankle"]
            x = 150 if side == "left" else 164
            ankle.update(x=x + 60 * sin(radians(70)), y=150 - 60 * cos(radians(70)))
        states[9]["raw_angle_deg"] = 70
        for index in (5, 4):
            timestamp = states[index]["timestamp_ms"] + 20
            poses.insert(index + 1, {**poses[index], "timestamp_ms": timestamp})
            states.insert(index + 1, {**states[index], "timestamp_ms": timestamp})
        original = analyze_session(poses, states, "squat", 0, method="contextual_attempts")
        result = analyze_session(poses, states, "squat", 0, method="natural")
        self.assertEqual(original["reps"][0]["reason"], "unresolved_turnaround")
        self.assertEqual(result["reps"][0]["status"], "measured")
        self.assertEqual(result["reps"][0]["coverage"], original["reps"][0]["coverage"])
        self.assertEqual(result["reps"][0]["turn_gap_bound_ms"], 80)
        self.assertEqual(result["count"], original["count"])

    def test_natural_partial_uses_relative_range_independently_of_absolute_gate(self):
        poses, states = synthetic_trace(minima=(45, 46, 44, 73, 74),
                                        events=("rep", "rep", "rep", "partial", "partial"))
        result = analyze_session(poses, states, "curl", method="natural")
        self.assertEqual(result["count"], 3)
        self.assertTrue(result["attempts"][0]["measurement"]["absolute_valid"])
        self.assertTrue(70 < result["attempts"][0]["rom_pct_reference"] < 85)
        self.assertIsNotNone(result["attempts"][0]["measurement"]["concentric_ms"])
        self.assertEqual([warning["code"] for warning in result["warnings"]], ["repeated_short_range"])

    def test_natural_coaching_publishes_once_per_continuing_tempo_change(self):
        poses, states = synthetic_trace(minima=(45,) * 10, slow_reps=(4, 5, 6, 8, 9, 10))
        result = analyze_session(poses, states, "curl", method="natural")
        lift = [warning["rep"] for warning in result["warnings"] if warning["code"] == "slower_concentric"]
        self.assertEqual(lift, [5, 9])


if __name__ == "__main__":
    unittest.main()
