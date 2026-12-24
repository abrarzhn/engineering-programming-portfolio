"""Compare true source-clock scheduling with LiteRT CPU or Qualcomm HTP calls."""

from argparse import ArgumentParser
from contextlib import ExitStack
import json
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter
from types import SimpleNamespace

import cv2

import scheduler
from movement import analyze_session
from edgeform.infer import (
    DETECTOR_OUTPUTS, DETECTOR_SHA, DETECTOR_SHAPE, POSE_OUTPUTS, POSE_SHA, POSE_SHAPE,
    LiteRunner, sha256,
)
from scheduling.tensor_runtime import GstRunner


class HybridPolicy(scheduler.Policy):
    """Keep the periodic active cadence and extend only a reliable rest interval."""

    def detector_reason(self, timestamp, track_valid, quiet, woke, scene):
        if self.last_detection is None:
            return "initial"
        if not track_valid:
            return "track_lost"
        if scene:
            return "scene_change"
        if woke:
            return "wake"
        if quiet and self.at_rest_pose:
            interval, reason = 400, "rest_refresh"
        else:
            interval, reason = scheduler.PERIODIC_MS, "periodic"
        return reason if timestamp - self.last_detection >= interval - .001 else None


class GuardedHybridPolicy(HybridPolicy):
    """Check an unusable tracked pose against a fresh detector on the next frame."""

    def __init__(self, mode):
        super().__init__(mode)
        self.unusable_tracked_pose = False

    def observed(self, timestamp, state, top):
        super().observed(timestamp, state, top)
        self.unusable_tracked_pose = (
            timestamp != self.last_detection and state["reason"] in ("camera_view", "missing_joints")
        )

    def detector_reason(self, timestamp, track_valid, quiet, woke, scene):
        reason = super().detector_reason(timestamp, track_valid, quiet, woke, scene)
        if reason is None and self.unusable_tracked_pose:
            return "invalid_tracked_pose"
        return reason


class ClockedExperiment(scheduler.Experiment):
    def __init__(self, args):
        policy_mode = "adaptive" if args.mode in {"hybrid", "guarded"} else args.mode
        super().__init__(SimpleNamespace(mode=policy_mode, exercise=args.exercise))
        if args.mode == "hybrid":
            self.policy = HybridPolicy(policy_mode)
        elif args.mode == "guarded":
            self.policy = GuardedHybridPolicy(policy_mode)
        self.backend = args.backend
        self.track_ids = set()
        self.feedback_time_ms = []
        self.coaching_stream = None
        self.coaching_history = []
        self.coaching_receipts = []

    def publish_event(self, trace, state, frame_start):
        if self.coaching_stream is None or state is None:
            return
        self.coaching_history.append((trace, state))
        if state["event"] is None:
            return
        poses, states = zip(*self.coaching_history)
        metrics = analyze_session(poses, states, state["exercise"], 3, method="natural")
        cue = {"timestamp_ms": state["timestamp_ms"], "event": state["event"], "count": metrics["count"],
               "calibration": metrics["calibration"]["status"],
               "warnings": [w["code"] for w in metrics["warnings"] if w["end_ms"] == state["timestamp_ms"]]}
        scheduler.dump(self.coaching_stream, cue)
        self.coaching_stream.flush()
        self.coaching_receipts.append({**cue, "frame_read_to_flush_ms": (perf_counter() - frame_start) * 1000})

    def process(self, bgr, index, timestamp, detector, estimator):
        started = perf_counter()
        if self.backend == "htp":
            detector.begin_frame(index, timestamp)
            estimator.begin_frame(index, timestamp)
        trace, state, detection_ms, pose_ms = super().process(
            bgr, index, timestamp, detector, estimator
        )
        trace["backend"] = self.backend
        if len(trace["people"]) == 1:
            self.track_ids.add(trace["people"][0]["person_id"])
        if state and state["event"]:
            self.feedback_time_ms.append((perf_counter() - started) * 1000)
        return trace, state, detection_ms, pose_ms


def run(args):
    if args.warmup < 0 or args.threads < 1:
        raise ValueError("Provide nonnegative warmup and an actual LiteRT CPU thread count")
    input_hashes = {"video_sha256": sha256(args.video), "detector_sha256": sha256(args.detector),
                    "pose_sha256": sha256(args.pose)}
    if (input_hashes["detector_sha256"], input_hashes["pose_sha256"]) != (DETECTOR_SHA, POSE_SHA):
        raise ValueError("The verified stable model pair is required")
    clock = scheduler.source_timestamps(args.video)
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    experiment = ClockedExperiment(args)
    startup = perf_counter()
    with ExitStack() as close:
        capture = scheduler.FFmpegCapture(args.video, display_orientation=args.display_orientation)
        close.callback(capture.release)
        if args.publish_coaching:
            experiment.coaching_stream = close.enter_context((args.output / "coaching-events.jsonl").open("x"))
        models = []
        for stage, path, shape, outputs in (
            ("detector", args.detector, DETECTOR_SHAPE, DETECTOR_OUTPUTS),
            ("pose", args.pose, POSE_SHAPE, POSE_OUTPUTS),
        ):
            model = (GstRunner(path, shape, outputs, args.delegate, stage, transport=args.transport)
                     if args.backend == "htp"
                     else LiteRunner(path, shape, outputs, args.threads))
            close.callback(model.close)
            models.append(model)
        startup_ms = (perf_counter() - startup) * 1000
        result = experiment.run(capture, clock, args.output, *models, args.warmup, "ffmpeg")
        if args.backend == "htp":
            for model in models:
                model.finish()
                expected = result[f"{model.stage}_calls"]
                if len(model.calls) != expected:
                    raise RuntimeError(f"{model.stage}: scheduler and GStreamer counts disagree")
                with (args.output / f"{model.stage}-pad-calls.jsonl").open("x") as stream:
                    for row in model.calls:
                        scheduler.dump(stream, row)
            result["appsrc_caps"] = {
                model.stage: model.source.get_property("caps").to_string() for model in models
            }
            result["model_input_caps"] = {}
            for model in models:
                caps = model.input_pad.get_current_caps()
                result["model_input_caps"][model.stage] = caps.to_string() if caps else None
            result["model_output_caps"] = {model.stage: model.caps for model in models}
            result["gst_version"] = models[0].gst.version_string()
            result["input_transport"] = args.transport
    result.update(
        input_hashes, source_name=args.video.name, mode=args.mode, exercise=args.exercise,
        runtime={"htp": "QIM SDK qtimltflite external HTP", "cpu": "LiteRT CPU"}[args.backend],
        platform=platform.platform(), python=sys.version.split()[0], opencv=cv2.__version__,
        threads=args.threads if args.backend == "cpu" else None, warmup_frames=args.warmup,
        startup_ms=startup_ms, decoder="ffmpeg",
        coordinate_orientation="display-matrix" if args.display_orientation else "encoded",
        decoded_width=capture.shape[1], decoded_height=capture.shape[0],
        decoder_timestamp_and_frame_check="FFprobe PTS compared to ordered FFmpeg BGR24 showinfo PTS "
                                          "and Adler-32 checksums for every source frame",
        timing_boundary="Decode through analysis and JSONL write/flush. Excludes model startup, "
                        "FFprobe, GStreamer EOS validation, display and network.",
        model_timing_boundary=("qtimltflite sink to source pad" if args.backend == "htp" else "LiteRT invoke"),
        rss_boundary="main process, excludes separate FFmpeg decoder child",
        cpu_boundary="main process plus FFmpeg decoder child",
        event_frame_to_feedback_compute_ms=experiment.feedback_time_ms,
        event_feedback_boundary="Start processing decoded event frame through analysis, excludes live capture "
                                "and display. Includes original JSON-ready trace construction.",
        distinct_single_person_continuity_tokens=len(experiment.track_ids),
        child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        ),
        child_rss_boundary="Largest waited child process (FFmpeg or FFprobe); not total RSS.",
        coaching_publications=experiment.coaching_receipts,
        coaching_publication_boundary="Before reading source frame through causal measurement and local JSONL flush."
                                      " Excludes live capture, client transport and display.",
        output_sha256={file.name: sha256(file) for file in args.output.glob("*.jsonl")},
    )
    board = Path("/proc/device-tree/model")
    if board.is_file():
        result["board_model"] = board.read_text().strip("\x00\n")
        result["boot_id"] = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    with (args.output / "run.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: result[k] for k in (
        "mode", "source_frames", "detector_calls", "pose_calls", "reps", "decode_through_output_fps"
    )}))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--pose", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=(*scheduler.MODES, "hybrid", "guarded"), required=True)
    parser.add_argument("--exercise", choices=("squat", "curl"), required=True)
    parser.add_argument("--backend", choices=("cpu", "htp"), required=True)
    parser.add_argument("--delegate", default="libQnnTFLiteDelegate.so")
    parser.add_argument("--transport", choices=("direct", "converter"), default="converter")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--display-orientation", action="store_true",
                        help="Apply the source display matrix while decoding without changing frame PTS")
    parser.add_argument("--publish-coaching", action="store_true",
                        help="Append causal natural coaching events and time the local flush")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
