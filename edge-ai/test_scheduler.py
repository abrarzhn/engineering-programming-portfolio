"""Regression tests for scheduler decisions and source-derived wakeups."""

import unittest
from dataclasses import dataclass
from io import BytesIO
from subprocess import CalledProcessError, CompletedProcess
from types import SimpleNamespace
from unittest.mock import patch
import zlib

import cv2
import numpy as np

from scheduler import FFmpegCapture, Policy, SourceMotion, ffprobe_diagnostics, source_timestamps, track_box


@dataclass(frozen=True)
class Box:
    xyxy: tuple
    score: float


class SchedulerTests(unittest.TestCase):
    def test_ffprobe_ignores_only_known_arm64_loader_warnings(self):
        observed = (
            "ffprobe: /lib/aarch64-linux-gnu/libOpenCL.so.1: no version information available "
            "(required by /lib/aarch64-linux-gnu/libavfilter.so.9)\n"
            "ffprobe: /lib/aarch64-linux-gnu/libOpenCL.so.1: no version information available "
            "(required by /lib/aarch64-linux-gnu/libavutil.so.58)\n"
        )
        self.assertEqual(ffprobe_diagnostics(observed), [])
        self.assertEqual(ffprobe_diagnostics(observed + "[h264 @ 123] error while decoding frame\n"),
                         ["[h264 @ 123] error while decoding frame"])
        unknown = observed.replace("libavutil.so.58", "libavutil.so.59")
        self.assertIn("libavutil.so.59", ffprobe_diagnostics(unknown)[0])
        valid_json = ('{"frames": [{"best_effort_timestamp_time": "1.000000"}, '
                      '{"best_effort_timestamp_time": "1.066667"}]}')
        with patch("scheduler.subprocess.run", return_value=CompletedProcess(
                ["ffprobe"], 0, stdout=valid_json, stderr=observed)) as probe:
            self.assertEqual(source_timestamps("test.mp4"), [0., 66.667])
            self.assertTrue(probe.call_args.kwargs["check"])
        with patch("scheduler.subprocess.run", side_effect=CalledProcessError(
                1, "ffprobe", output=valid_json, stderr=observed)):
            with self.assertRaises(CalledProcessError):
                source_timestamps("test.mp4")

    def test_ffmpeg_frame_requires_matching_sequence_and_byte_checksum(self):
        raw = bytes(range(18))
        for index, payload, error in [
            (0, raw, None),
            (1, raw, "frame sequence changed"),
            (0, raw[::-1], "frame bytes disagree"),
        ]:
            with self.subTest(index=index, error=error):
                capture = FFmpegCapture("test.mp4")
                capture.process = SimpleNamespace(stdout=BytesIO(payload))
                capture.metadata.put((index, 66.667, 3, 2, zlib.adler32(raw, 0)))
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        capture.read()
                else:
                    ok, frame = capture.read()
                    self.assertTrue(ok)
                    self.assertEqual(frame.tobytes(), raw)
                    self.assertEqual(capture.timestamp_ms, 66.667)

    def test_ready_requires_actual_confident_pose(self):
        policy = Policy("adaptive")
        policy.detected(0)
        policy.observed(200, {"phase": "ready", "angle_deg": 168, "confidence": .4}, 155)
        self.assertTrue(policy.needs_pose(230, 30, True))
        policy.observed(230, {"phase": "ready", "angle_deg": 160, "confidence": .8}, 155)
        self.assertTrue(policy.needs_pose(260, 30, True))
        policy.observed(260, {"phase": "ready", "angle_deg": 168, "confidence": .8}, 155)
        self.assertFalse(policy.needs_pose(290, 30, True))

    def test_active_motion_and_heartbeat_both_request_pose(self):
        policy = Policy("adaptive")
        policy.detected(0)
        policy.observed(300, {"phase": "ready", "angle_deg": 168, "confidence": .8}, 155)
        self.assertTrue(policy.needs_pose(333, 33, False))
        self.assertTrue(policy.needs_pose(433, 33, True))
        self.assertTrue(policy.needs_pose(400, 45, True))
        self.assertFalse(policy.needs_pose(366.667, 66.667, True))
        self.assertTrue(policy.needs_pose(433.333, 66.666, True))
        policy.observed(400, {"phase": "returning", "angle_deg": 168, "confidence": .8}, 155)
        self.assertTrue(policy.needs_pose(433, 33, True))

    def test_adaptive_redetects_on_wake_and_bad_track(self):
        policy = Policy("adaptive")
        policy.detected(300)
        policy.observed(300, {"phase": "ready", "angle_deg": 168, "confidence": .8}, 155)
        self.assertIsNone(policy.detector_reason(333, True, True, False, False))
        self.assertEqual(policy.detector_reason(333, True, False, True, False), "wake")
        self.assertEqual(policy.detector_reason(333, True, True, False, True), "scene_change")
        self.assertEqual(policy.detector_reason(333, False, True, False, False), "track_lost")
        self.assertEqual(policy.detector_reason(800, True, True, False, False), "rest_refresh")

    def test_periodic_interval_is_constant_for_valid_track(self):
        policy = Policy("periodic")
        policy.detected(300)
        self.assertIsNone(policy.detector_reason(460, True, False, True, True))
        self.assertEqual(policy.detector_reason(520, True, True, False, False), "periodic")
        self.assertTrue(policy.needs_pose(520, 100, True))

    def test_small_local_motion_wakes_and_changes_rest_reference(self):
        motion = SourceMotion()
        gray = np.zeros((96, 160), dtype=np.uint8)
        for i in range(12):
            quiet, woke, scene = motion.update(gray, 33 * i)
        self.assertEqual((quiet, woke, scene), (True, False, False))
        moved = gray.copy()
        moved[10:24, 15:29] = 40
        self.assertEqual(motion.update(moved, 396), (False, True, False))
        for i in range(13, 26):
            quiet, woke, scene = motion.update(moved, 33 * i)
        self.assertTrue(quiet)
        self.assertEqual(motion.update(gray, 858), (False, True, False))

    def test_slow_drift_detected_from_rest_reference(self):
        motion = SourceMotion()
        gray = np.zeros((96, 160), dtype=np.uint8)
        for i in range(12):
            motion.update(gray, 33 * i)
        transitions = [motion.update(gray + step, 363 + 33 * step) for step in range(1, 15)]
        self.assertTrue(any(woke for _, woke, _ in transitions))

    def test_roi_flow_tracks_translation_and_reports_loss(self):
        rng = np.random.default_rng(4320)
        gray = np.zeros((96, 160), dtype=np.uint8)
        gray[23:71, 58:108] = rng.integers(0, 255, size=(48, 50), dtype=np.uint8)
        translated = cv2.warpAffine(gray, np.float32([[1, 0, 4], [0, 1, -2]]), (160, 96))
        original = Box((50, 18, 115, 76), .9)
        tracked = track_box(original, gray, translated, 160, 96)
        self.assertIsNotNone(tracked)
        np.testing.assert_allclose(tracked.xyxy, (54, 16, 119, 74), atol=.2)
        self.assertIsNone(track_box(original, np.zeros_like(gray), translated, 160, 96))


if __name__ == "__main__":
    unittest.main()
