import unittest

try:
    from subject_association import AnchoredDuplicateSelector, Box
except ModuleNotFoundError:
    AnchoredDuplicateSelector = None

BODY = (100, 40, 160, 240)
FRAGMENT = (120, 42, 155, 162)
DISTINCT = (180, 70, 212, 187)
FOREIGN_NEAR = (135, 30, 200, 240)


def frame(*item):
    return [Box(bounds, score) for bounds, score in item]


class AnchoredDuplicateSelectorTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(AnchoredDuplicateSelector, "Optional duplicate selector missing")
        self.tracker = AnchoredDuplicateSelector()

    def anchor(self):
        body = frame((BODY, .85))
        self.tracker.update(0, body)
        self.tracker.update(66.67, body)

    def test_keeps_anchored_body_with_one_nested_fragment(self):
        self.anchor()
        boxes = frame((FRAGMENT, .51), (BODY, .79))
        r = self.tracker.update(133.33, boxes)
        self.assertEqual((r.index, r.status), (1, "probable_nested_duplicate"))

    def test_cannot_guess_a_subject_without_clean_anchor(self):
        self.assertIsNone(self.tracker.update(0, frame((BODY, .8), (FRAGMENT, .51))).index)

    def test_never_overrides_distinct_or_competing_full_box(self):
        self.anchor()
        self.assertIsNone(self.tracker.update(133.33, frame((BODY, .86), (DISTINCT, .5))).index)
        self.tracker = AnchoredDuplicateSelector()
        self.anchor()
        self.assertIsNone(self.tracker.update(133.33, frame((BODY, .86), (FOREIGN_NEAR, .5))).index)

    def test_never_invents_a_box_and_needs_new_anchor_after_dropout(self):
        self.anchor()
        self.assertEqual(self.tracker.update(133.33, []).status, "no_detection")
        r = self.tracker.update(200, frame((BODY, .86), (FRAGMENT, .5)))
        self.assertIsNone(r.index)

    def test_recovery_expires_without_unambiguous_observation(self):
        self.anchor()
        pair = frame((BODY, .9), (FRAGMENT, .5))
        self.assertEqual(self.tracker.update(133.33, pair).index, 0)
        self.assertEqual(self.tracker.update(200, pair).index, 0)
        self.assertIsNone(self.tracker.update(266.67, pair).index)

    def test_small_score_gap_and_more_than_two_boxes_abstain(self):
        self.anchor()
        self.assertIsNone(self.tracker.update(133.33, frame((BODY, .74), (FRAGMENT, .71))).index)
        self.tracker = AnchoredDuplicateSelector()
        self.anchor()
        third = (DISTINCT, .51)
        self.assertIsNone(self.tracker.update(133.33, frame((BODY, .86), (FRAGMENT, .5), third)).index)


if __name__ == "__main__":
    unittest.main()
