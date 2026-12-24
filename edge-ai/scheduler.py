"""Run an experimental, timestamped fixed/periodic/adaptive inference ablation."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from fractions import Fraction
import json
import math
from pathlib import Path
import platform
from queue import Empty, Queue
import re
import resource
import subprocess
import sys
from threading import Thread
from time import perf_counter, process_time
import zlib

import cv2
import numpy as np


MODES = ("fixed", "periodic", "adaptive")
PERIODIC_MS = 200
ACTIVE_MS = 100
REST_MS = 500
QUIET_MS = 250
POSE_MS = 110
MAX_POSE_INTERVAL_MS = 135
CONFIDENCE_FLOOR = .50
READY_MARGIN_DEG = 7
_ARM64_OPENCL_WARNINGS = frozenset(
    "ffprobe: /lib/aarch64-linux-gnu/libOpenCL.so.1: no version information available "
    f"(required by /lib/aarch64-linux-gnu/{library})"
    for library in ("libavfilter.so.9", "libavutil.so.58")
)
_SHOWINFO_TIMEBASE = re.compile(r"config in time_base:\s*(\d+/\d+)")
_SHOWINFO_FRAME = re.compile(
    r"\bn:\s*(\d+)\s+pts:\s*(-?\d+).*?\bs:(\d+)x(\d+)\b.*?\bchecksum:([0-9A-Fa-f]{8})"
)


class Policy:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError(f"Unknown scheduling mode {mode}")
        self.mode = mode
        self.last_detection = None
        self.last_pose = None
        self.reliable = False
        self.at_rest_pose = False

    def detected(self, timestamp):
        self.last_detection = timestamp

    def observed(self, timestamp, state, top):
        self.last_pose = timestamp
        self.reliable = (
            state["confidence"] is not None and state["confidence"] >= CONFIDENCE_FLOOR
        )
        self.at_rest_pose = (
            self.reliable and state["phase"] == "ready"
            and state["angle_deg"] >= top + READY_MARGIN_DEG
        )

    def detector_reason(self, timestamp, track_valid, quiet, woke, scene):
        if self.mode == "fixed":
            return "fixed"
        if self.last_detection is None:
            return "initial"
        if self.mode == "adaptive":
            if scene:
                return "scene_change"
            if woke:
                return "wake"
        if not track_valid:
            return "track_lost"
        if self.mode == "adaptive" and not self.reliable:
            return "pose_confidence"
        interval, reason = PERIODIC_MS, "periodic"
        if self.mode == "adaptive":
            at_rest = quiet and self.at_rest_pose
            interval, reason = (REST_MS, "rest_refresh") if at_rest else (ACTIVE_MS, "active_refresh")
        return reason if timestamp - self.last_detection >= interval - .001 else None

    def needs_pose(self, timestamp, frame_interval, quiet):
        if self.mode != "adaptive" or not quiet or not self.at_rest_pose:
            return True
        elapsed = timestamp - self.last_pose
        # An actual pose heartbeat caps the gap on regularly sampled video. Do
        # not project a pose or reuse an analyzer sample across skipped frames.
        return elapsed >= POSE_MS or elapsed + frame_interval > MAX_POSE_INTERVAL_MS + .001


class SourceMotion:
    """Measure full-source luma changes even when neither model is called."""

    def __init__(self):
        self.previous = None
        self.anchor = None
        self.last_motion = None
        self.quiet = False

    @staticmethod
    def level(gray, reference):
        delta = cv2.absdiff(gray, reference)
        # Blocks are 12 × 20 at the processor's 160 × 96 resolution. A localized
        # hand/arm motion can exceed this test while the background is still.
        blocks = delta.reshape(8, 12, 8, 20).mean(axis=(1, 3))
        moving = float(blocks.max()) >= 2.6
        scene = float((delta >= 12).mean()) >= .45
        return moving or scene, scene

    def update(self, gray, timestamp):
        if self.previous is None:
            self.previous = self.anchor = gray
            self.last_motion = timestamp
            return False, False, False
        moving, scene = self.level(gray, self.previous)
        drift, _ = self.level(gray, self.anchor)
        woke = self.quiet and (moving or drift)
        if moving or drift:
            self.last_motion = timestamp
            self.anchor = gray
        self.previous = gray
        self.quiet = timestamp - self.last_motion >= QUIET_MS
        return self.quiet, woke, scene


def track_box(box, previous, gray, width, height):
    """Translate a bounded ROI from a median of bidirectionally checked flow."""
    if box is None or previous is None:
        return None
    gh, gw = gray.shape
    sx, sy = gw / width, gh / height
    x0, y0, x1, y1 = box.xyxy
    inset_x, inset_y = .12 * (x1 - x0), .12 * (y1 - y0)
    mask = np.zeros_like(gray)
    mask[round((y0 + inset_y) * sy):round((y1 - inset_y) * sy),
         round((x0 + inset_x) * sx):round((x1 - inset_x) * sx)] = 255
    points = cv2.goodFeaturesToTrack(previous, maxCorners=28, qualityLevel=.015,
                                    minDistance=3, mask=mask)
    if points is None or len(points) < 5:
        return None
    current, valid, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None,
                                                winSize=(15, 15), maxLevel=2)
    if current is None or not np.isfinite(current).all():
        return None
    reverse, reverse_valid, _ = cv2.calcOpticalFlowPyrLK(
        gray, previous, current, None, winSize=(15, 15), maxLevel=2)
    if reverse is None or not np.isfinite(reverse).all():
        return None
    consistent = np.linalg.norm(points[:, 0] - reverse[:, 0], axis=1) <= 1.25
    good = valid.ravel().astype(bool) & reverse_valid.ravel().astype(bool) & consistent
    if good.sum() < max(5, len(points) * .55):
        return None
    dx, dy = np.median(current[good, 0] - points[good, 0], axis=0)
    if abs(dx) / sx > .2 * (x1 - x0) or abs(dy) / sy > .2 * (y1 - y0):
        return None
    coords = (max(0., x0 + dx / sx), max(0., y0 + dy / sy),
              min(float(width), x1 + dx / sx), min(float(height), y1 + dy / sy))
    if min(coords[2] - coords[0], coords[3] - coords[1]) < 4:
        return None
    return type(box)(tuple(float(value) for value in coords), box.score)


def ffprobe_diagnostics(stderr):
    """Keep decoding diagnostics; the two tested loader warnings carry no PTS errors."""
    lines = [row.strip() for row in stderr.splitlines()]
    return [row for row in lines if row and row not in _ARM64_OPENCL_WARNINGS]


def source_timestamps(video):
    """Read stream presentation timestamps in display order, relative to frame 0."""
    try:
        result = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
            "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(video),
        ], check=True, capture_output=True, text=True)
    except FileNotFoundError as error:
        raise RuntimeError("Install ffprobe (FFmpeg) to verify source timestamps") from error
    diagnostics = ffprobe_diagnostics(result.stderr)
    if diagnostics:
        raise ValueError("ffprobe reported a video error: " + "\n".join(diagnostics))
    values = [float(frame["best_effort_timestamp_time"]) * 1000
              for frame in json.loads(result.stdout)["frames"]]
    clock = [round(value - values[0], 6) for value in values]
    if not clock or any(not math.isfinite(value) for value in clock) or any(
            earlier >= later for earlier, later in zip(clock, clock[1:])):
        raise ValueError("Expected strictly increasing source presentation timestamps")
    return clock


class FFmpegCapture:
    """Pair raw BGR bytes with display-order FFmpeg showinfo records."""

    def __init__(self, video, *, display_orientation=False):
        self.video = video
        self.display_orientation = display_orientation
        self.process = None
        self.metadata = Queue()
        self.diagnostics = []
        self.index = 0
        self.timestamp_ms = None
        self.shape = None

    def start(self):
        self.process = subprocess.Popen([
            "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "level+info", "-xerror",
            "-err_detect", "explode", "-threads", "1", "-copyts",
            *([] if self.display_orientation else ["-noautorotate"]),
            "-i", str(self.video), "-map", "0:v:0", "-an", "-sn", "-dn",
            "-filter_threads", "1", "-vf", "format=bgr24,showinfo",
            "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-threads", "1",
            "-f", "rawvideo", "pipe:1",
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.reader = Thread(target=self.read_showinfo, daemon=True)
        self.reader.start()

    def read_showinfo(self):
        # FFmpeg can write diagnostics while stdout fills. Drain stderr in a
        # separate thread so the raw frame reader never blocks its progress.
        timebase = None
        try:
            for raw_line in self.process.stderr:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if any(level in line for level in ("[error]", "[fatal]", "[panic]")):
                    self.diagnostics.append(line)
                if "Parsed_showinfo_" not in line:
                    continue
                if match := _SHOWINFO_TIMEBASE.search(line):
                    timebase = Fraction(match[1])
                if match := _SHOWINFO_FRAME.search(line):
                    if timebase is None:
                        raise ValueError("FFmpeg showinfo omitted its input time base")
                    index, pts, width, height = map(int, match.groups()[:4])
                    self.metadata.put((index, float(1000 * pts * timebase),
                                       width, height, int(match[5], 16)))
        except (OSError, ValueError, ZeroDivisionError) as error:
            self.diagnostics.append(str(error))
        finally:
            self.metadata.put(None)

    def read(self):
        if self.process is None:
            self.start()
        try:
            frame = self.metadata.get(timeout=30)
        except Empty as error:
            raise TimeoutError("Timed out waiting for FFmpeg showinfo; no frame clock available") from error
        if frame is None:
            if self.process.stdout.read(1):
                raise ValueError("FFmpeg emitted unpaired raw frame bytes")
            status = self.process.wait(timeout=5)
            if status or self.diagnostics:
                raise ValueError(f"FFmpeg decoder exit {status}: " + "\n".join(self.diagnostics))
            return False, None
        index, timestamp, width, height, checksum = frame
        if index != self.index:
            raise ValueError(f"FFmpeg source frame sequence changed at index {self.index}")
        shape = (height, width, 3)
        if self.shape is not None and self.shape != shape:
            raise ValueError("FFmpeg decoded a changing frame size")
        raw = self.process.stdout.read(math.prod(shape))
        if len(raw) != math.prod(shape) or zlib.adler32(raw, 0) != checksum:
            raise ValueError(f"FFmpeg frame bytes disagree with showinfo at index {index}")
        self.index += 1
        self.timestamp_ms, self.shape = timestamp, shape
        return True, np.frombuffer(raw, dtype=np.uint8).reshape(shape)

    def release(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=5)
        self.reader.join(timeout=5)
        self.process.stdout.close()
        self.process.stderr.close()


def dump(stream, value):
    stream.write(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")


class Experiment:
    def __init__(self, args):
        from edgeform.logic import Analyzer
        from edgeform.infer import SoloTrack

        self.policy = Policy(args.mode)
        self.analyzer = Analyzer(args.exercise)
        self.identity = SoloTrack()
        self.source_motion = SourceMotion()
        self.gray = self.box = self.previous_timestamp = None
        self.stats = Counter()
        self.events = []
        self.latency = []
        self.detector_latency = []
        self.pose_latency = []
        self.min_angle = self.max_angle = self.last_ready_angle = None
        self.recent_skip = False
        self.pending_wake = None
        self.wake_to_pose_ms = []

    def process(self, bgr, index, timestamp, detector, estimator):
        from edgeform.infer import MODEL, decode_boxes, decode_pose, make_crop, make_detector_input
        from edgeform.schema import Frame

        height, width = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        quiet = woke = scene = False
        tracked = None
        if self.policy.mode != "fixed":
            tiny = cv2.resize(bgr, (160, 96), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(tiny, cv2.COLOR_BGR2GRAY)
            if self.policy.mode == "adaptive":
                quiet, woke, scene = self.source_motion.update(gray, timestamp)
            detector_reason = self.policy.detector_reason(timestamp, self.box is not None,
                                                          quiet, woke, scene)
            if detector_reason is None:
                tracked = track_box(self.box, self.gray, gray, width, height)
                if tracked is None:
                    self.stats["flow_failures"] += 1
                    detector_reason = "track_lost"
            self.gray = gray
        else:
            detector_reason = "fixed"
        detector_ms = None
        if detector_reason:
            tensor, sx, sy = make_detector_input(rgb)
            (boxes, scores, classes), detector_ms = detector.run(tensor)
            detections = decode_boxes(boxes, scores, classes, sx, sy, width, height, .4, .30)
            self.policy.detected(timestamp)
            self.stats["detector_calls"] += 1
            self.stats[f"detection_{detector_reason}"] += 1
        else:
            detections = [tracked]
            self.stats["tracked_frames"] += 1
        self.box = detections[0] if len(detections) == 1 else None
        person_id = self.identity.update(self.box)
        interval = 0. if self.previous_timestamp is None else timestamp - self.previous_timestamp
        self.previous_timestamp = timestamp
        pose_ms = None
        people = []
        if self.box is None:
            status = "multiple_people" if detections else "no_person"
            people = [{"person_id": f"ambiguous-{i}", "keypoints": {}}
                      for i in range(len(detections))]
        elif detector_reason or self.policy.needs_pose(timestamp, interval, quiet):
            crop, inverse = make_crop(rgb, self.box)
            (heat,), pose_ms = estimator.run(crop)
            people = [{"person_id": person_id,
                       "keypoints": decode_pose(heat[0], inverse, width, height)}]
            status = "pose_observed"
            self.stats["pose_calls"] += 1
        else:
            status = "pose_skipped"
            self.recent_skip = True
        self.stats[status] += 1
        if self.recent_skip and woke:
            self.stats["source_wakes_after_skip"] += 1
            self.recent_skip = False
            if self.pending_wake is None:
                self.pending_wake = timestamp
        if self.pending_wake is not None and status == "pose_observed":
            self.wake_to_pose_ms.append(round(timestamp - self.pending_wake, 6))
            self.pending_wake = None

        trace = {
            "schema_version": 1, "timestamp_ms": timestamp, "frame_index": index,
            "width": width, "height": height, "model": MODEL, "backend": "cpu",
            "coordinate_system": "source_pixels_xy", "people": people,
            "observation_status": status, "detector_reason": detector_reason,
            "source_quiet": quiet, "source_woke": woke, "scene_change": scene,
        }
        state = None
        if status != "pose_skipped":
            state = self.analyzer.update(Frame.from_dict(trace))
            self.policy.observed(timestamp, state, self.analyzer.top)
            self.record_event(state)
        return trace, state, detector_ms, pose_ms

    def record_event(self, state):
        angle = state["raw_angle_deg"]
        if angle is not None:
            self.stats["valid_angles"] += 1
        if state["phase"] not in ("ready", "seeking_start", "unavailable"):
            if self.min_angle is None:
                self.min_angle = self.max_angle = (
                    self.last_ready_angle if self.last_ready_angle is not None else angle)
            self.min_angle = min(self.min_angle, angle)
            self.max_angle = max(self.max_angle, angle)
        if state["event"] is not None:
            excursion = None
            if self.min_angle is not None and angle is not None:
                excursion = round(max(self.max_angle, angle) - min(self.min_angle, angle), 2)
            self.events.append({"timestamp_ms": state["timestamp_ms"], "event": state["event"],
                                "form": state["form"], "observed_angle_excursion_deg": excursion})
        if state["phase"] in ("ready", "seeking_start", "unavailable"):
            if state["phase"] != "ready" or state["event"] is not None:
                self.min_angle = self.max_angle = None
            if state["phase"] != "ready":
                self.last_ready_angle = None
            if state["phase"] == "ready":
                self.last_ready_angle = angle

    def publish_event(self, trace, state, frame_start):
        """Optional per-frame consumer after the observation and state are written."""

    def run(self, capture, clock, output, detector, estimator, warmup, decoder):
        with ExitStack() as close:
            observations = close.enter_context((output / "observations.jsonl").open("x"))
            analyses = close.enter_context((output / "analysis.jsonl").open("x"))
            timings = close.enter_context((output / "timings.jsonl").open("x"))
            started, cpu_started = perf_counter(), process_time()
            children_started = resource.getrusage(resource.RUSAGE_CHILDREN)
            for index, timestamp in enumerate(clock):
                frame_start = perf_counter()
                ok, bgr = capture.read()
                if not ok:
                    raise ValueError(f"{decoder} ended at {index} frames, ffprobe observed {len(clock)}")
                # A count match alone would miss a reorder or wrong orientation path.
                decoded_pts = (capture.timestamp_ms if decoder == "ffmpeg"
                               else capture.get(cv2.CAP_PROP_POS_MSEC))
                if index == 0:
                    initial_pts = decoded_pts
                if not math.isfinite(decoded_pts) or abs(decoded_pts - initial_pts - timestamp) > 1.0:
                    raise ValueError(f"{decoder} and ffprobe presentation clocks differ at frame {index}: "
                                     f"decoded {decoded_pts - initial_pts:.6f} vs probed {timestamp:.6f} ms")
                trace, state, detector_ms, pose_ms = self.process(bgr, index, timestamp, detector, estimator)
                dump(observations, trace)
                if state is not None:
                    dump(analyses, state)
                self.publish_event(trace, state, frame_start)
                elapsed = (perf_counter() - frame_start) * 1000
                if index >= warmup:
                    self.latency.append(elapsed)
                    if detector_ms is not None:
                        self.detector_latency.append(detector_ms)
                    if pose_ms is not None:
                        self.pose_latency.append(pose_ms)
                dump(timings, {"frame_index": index, "timestamp_ms": timestamp,
                               "frame_pipeline_ms": elapsed, "detector_ms": detector_ms,
                               "pose_ms": pose_ms, "warmup": index < warmup})
            if capture.read()[0]:
                raise ValueError(f"{decoder} decoded extra frames after the ffprobe timestamp list")
            for stream in (observations, analyses, timings):
                stream.flush()
            wall, cpu = perf_counter() - started, process_time() - cpu_started
            children = resource.getrusage(resource.RUSAGE_CHILDREN)
            decoder_cpu = (children.ru_utime - children_started.ru_utime
                           + children.ru_stime - children_started.ru_stime)
        return self.summary(len(clock), wall, cpu + decoder_cpu)

    def summary(self, frames, wall, cpu):
        def latency_summary(values):
            if not values:
                return None
            return {f"p{percentile}": round(float(np.percentile(values, percentile)), 4)
                    for percentile in (50, 95)}

        return {
            "source_frames": frames,
            "detector_calls": self.stats["detector_calls"], "pose_calls": self.stats["pose_calls"],
            "pose_coverage": self.stats["pose_calls"] / frames,
            "valid_angle_coverage": self.stats["valid_angles"] / frames,
            "steady_measured_frames": len(self.latency),
            "wall_seconds": wall, "process_cpu_seconds": cpu, "effective_cpu_cores": cpu / wall,
            "decode_through_output_fps": frames / wall,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
                1 if sys.platform == "darwin" else 1024
            ),
            "source_frame_pipeline_ms": latency_summary(self.latency),
            "per_detector_invoke_ms": latency_summary(self.detector_latency),
            "per_pose_invoke_ms": latency_summary(self.pose_latency),
            "source_wake_to_next_pose_ms": self.wake_to_pose_ms,
            "source_wake_without_later_pose": self.pending_wake is not None,
            "stats": dict(self.stats), "reps": self.analyzer.reps, "events": self.events,
        }


def run(args):
    from edgeform.infer import (DETECTOR_OUTPUTS, DETECTOR_SHA, DETECTOR_SHAPE, POSE_OUTPUTS,
                                POSE_SHA, POSE_SHAPE, LiteRunner, sha256)

    input_hashes = {"detector_sha256": sha256(args.detector), "pose_sha256": sha256(args.pose),
                    "video_sha256": sha256(args.video)}
    if input_hashes["detector_sha256"] != DETECTOR_SHA or input_hashes["pose_sha256"] != POSE_SHA:
        raise ValueError("Use the pinned verified stable YOLO-X and HRNetPose TFLite model pair")
    if args.threads < 1 or args.warmup < 0:
        raise ValueError("Threads must be positive and warmup must be nonnegative")
    clock = source_timestamps(args.video)
    experiment = Experiment(args)
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    with ExitStack() as close:
        capture = (FFmpegCapture(args.video) if args.decoder == "ffmpeg"
                   else cv2.VideoCapture(str(args.video), cv2.CAP_FFMPEG))
        close.callback(capture.release)
        if args.decoder == "opencv" and not capture.isOpened():
            raise ValueError("OpenCV FFmpeg cannot open the source video")
        detector = LiteRunner(args.detector, DETECTOR_SHAPE, DETECTOR_OUTPUTS, args.threads)
        close.callback(detector.close)
        estimator = LiteRunner(args.pose, POSE_SHAPE, POSE_OUTPUTS, args.threads)
        close.callback(estimator.close)
        result = experiment.run(capture, clock, args.output, detector, estimator, args.warmup,
                                args.decoder)
    result.update(input_hashes, source_name=args.video.name, mode=args.mode, exercise=args.exercise,
                  runtime="LiteRT CPU", threads=args.threads, warmup_frames=args.warmup,
                  execution_platform=platform.platform(), python_version=platform.python_version(),
                  opencv_version=cv2.__version__, finished_utc=datetime.now(timezone.utc).isoformat(),
                  decoder=args.decoder,
                  timing_boundary=f"{args.decoder} decode, timestamp validation, tracking/motion, model calls, "
                                  "pose decode and coach update through JSONL write/flush. "
                                  "Excludes ffprobe, model startup and dashboard.",
                  timestamp_method="relative source ffprobe best_effort_timestamp_time checked "
                                   "against each decoded frame within 1 ms",
                  decoder_timestamp_and_frame_check=(
                      "ffmpeg BGR24 showinfo ordered PTS and Adler-32 checksums"
                      if args.decoder == "ffmpeg" else "OpenCV FFmpeg presentation timestamps"),
                  cpu_boundary="Python scheduler plus FFmpeg decoder child when used",
                  rss_boundary="Python scheduler process; excludes separate FFmpeg decoder child",
                  scheduler_config={"periodic_ms": PERIODIC_MS, "active_ms": ACTIVE_MS,
                                    "rest_ms": REST_MS, "quiet_ms": QUIET_MS,
                                    "pose_heartbeat_ms": POSE_MS,
                                    "max_pose_interval_ms": MAX_POSE_INTERVAL_MS,
                                    "joint_confidence_floor": CONFIDENCE_FLOOR,
                                    "ready_above_top_deg": READY_MARGIN_DEG})
    result["output_sha256"] = {path.name: sha256(path) for path in args.output.glob("*.jsonl")}
    with (args.output / "run.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return {key: result[key] for key in ("source_frames", "detector_calls", "pose_calls", "reps",
                                         "decode_through_output_fps", "mode", "exercise")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--pose", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--exercise", choices=("squat", "curl"), required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--decoder", choices=("opencv", "ffmpeg"), default="opencv")
    print(json.dumps(run(parser.parse_args())))


if __name__ == "__main__":
    main()
