from math import cos, radians, sin, tan
import unittest

from edgeform.schema import Frame, Keypoint, Person

try:
    from squat_cycles import SquatCounter
except ModuleNotFoundError:
    SquatCounter = None


def pose(time, angle, person_id="lifter", left=True, right=True, extra=False, hip_travel=True):
    points = {}
    half_angle = radians((180 - angle) / 2)
    for side, available, offset in (("left", left, 0), ("right", right, 12)):
        if not available:
            continue
        x = 110 + offset
        y = 300
        leg_y = 55 * cos(half_angle) if hip_travel else 55
        knee_x = 55 * (sin(half_angle) if hip_travel else tan(half_angle))
        points.update({
            f"{side}_ankle": Keypoint(x, y, .9),
            f"{side}_knee": Keypoint(x + knee_x, y - leg_y, .9),
            f"{side}_hip": Keypoint(x, y - 2 * leg_y, .9),
        })
    person = Person(person_id, points)
    people = (person, Person("bystander", points)) if extra else (person,)
    return Frame(time, 320, 360, "fixture", "cpu", people)


UPRIGHT = [180] * 5
DESCENT = [172, 160, 145, 130, 115, 103]
ASCENT = [112, 126, 140, 155, 167, 177] + UPRIGHT
FULL = DESCENT + [100] * 5 + ASCENT


def replay(values, spacing=1000 / 7.5, edits=None, variant="fused"):
    counter = SquatCounter(variant)
    return [counter.update(pose(i * spacing, angle, **(edits or {}).get(i, {})))
            for i, angle in enumerate(values)]


class SquatCounterTests(unittest.TestCase):
    def test_detects_two_unambiguous_cycles_once_each_at_seven_point_five_fps(self):
        self.assertIsNotNone(SquatCounter, "The causal count candidate is missing")
        rows = replay(UPRIGHT + FULL + FULL)
        completions = [row for row in rows if row["counted"]]
        self.assertEqual([row["reps"] for row in completions], [1, 2])
        self.assertTrue(all(row["angle_deg"] >= 150 for row in completions))

    def test_shallow_and_jitter_excursions_are_partial_or_ignored(self):
        self.assertIsNotNone(SquatCounter)
        shallow = DESCENT[:4] + [124] * 4 + ASCENT[1:]
        rows = replay(UPRIGHT + shallow + [174, 176, 180] * 5)
        self.assertEqual(rows[-1]["reps"], 0)
        self.assertTrue(any(row["event"] == "partial" for row in rows))

    def test_pose_with_no_hip_travel_is_rejected_by_corroboration(self):
        self.assertIsNotNone(SquatCounter)
        values = UPRIGHT + FULL
        frozen_height = {i: {"hip_travel": False} for i in range(len(values))}
        self.assertEqual(replay(values, edits=frozen_height)[-1]["reps"], 0)
        self.assertEqual(replay(values, edits=frozen_height, variant="knee_only")[-1]["reps"], 1)

    def test_no_count_across_truncation_track_change_or_ambiguity(self):
        self.assertIsNotNone(SquatCounter)
        prefix = UPRIGHT + DESCENT + [100] * 6
        self.assertEqual(replay(prefix)[-1]["reps"], 0)
        continuation = prefix + ASCENT
        for edits in (
            {i: {"person_id": "another"} for i in range(len(prefix), len(continuation))},
            {len(prefix): {"extra": True}},
            {i: {"left": False, "right": False} for i in range(len(prefix) - 3, len(prefix))},
        ):
            with self.subTest(edits=edits):
                self.assertEqual(replay(continuation, edits=edits)[-1]["reps"], 0)
        self.assertEqual(replay(DESCENT[-2:] + [100] * 6 + ASCENT)[-1]["reps"], 0)

    def test_does_not_join_descent_and_ascent_from_different_legs(self):
        self.assertIsNotNone(SquatCounter)
        values = UPRIGHT + FULL
        split = len(UPRIGHT + DESCENT) + 3
        edits = {i: {"left": i <= split, "right": i > split} for i in range(len(values))}
        self.assertEqual(replay(values, edits=edits)[-1]["reps"], 0)

    def test_recovers_whole_cycle_on_other_leg_after_limbs_have_equal_standing_confidence(self):
        self.assertIsNotNone(SquatCounter)
        values = UPRIGHT + FULL
        edits = {i: {"left": False} for i in range(7, 15)}
        completions = [row for row in replay(values, edits=edits) if row["counted"]]
        self.assertEqual([(row["reps"], row["side"]) for row in completions], [(1, "right")])

    def test_duplicate_frames_do_not_advance_dwell(self):
        self.assertIsNotNone(SquatCounter)
        counter = SquatCounter()
        counter.update(pose(100, 180))
        with self.assertRaises(ValueError):
            counter.update(pose(100, 100))


if __name__ == "__main__":
    unittest.main()
