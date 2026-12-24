"""Run the inherited A2 YOLO-X and HRNetPose models on a local video."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import sys
import time

import cv2
import numpy as np


COCO_ORDER = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle",
)
MODEL = "YOLO-X + HRNetPose W8A8"
DETECTOR_SHA = "bad3ce8f344d9e677e9e2b9109a48b29518e89e156e20d0a098c55cc196934f8"
POSE_SHA = "d798ae2bba69795bc0a7c14bb07910a1d41da22b3c295dd28e24fe3cac816c77"
DETECTOR_SHAPE = (640, 640, 3)
POSE_SHAPE = (256, 192, 3)
DETECTOR_OUTPUTS = ((1, 8400, 4), (1, 8400), (1, 8400))
POSE_OUTPUTS = ((1, 64, 48, 17),)


@dataclass(frozen=True)
class DetectorBox:
    xyxy: tuple[float, float, float, float]
    score: float


def make_detector_input(rgb):
    """Resize with top-left alignment and zero padding, as validated in A2."""
    height, width = rgb.shape[:2]
    scale = 640 / max(height, width)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    padded = np.zeros(DETECTOR_SHAPE, dtype=np.uint8)
    padded[:resized_height, :resized_width] = cv2.resize(
        rgb, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )
    return padded, resized_width / width, resized_height / height


def decode_boxes(boxes, scores, classes, scale_x, scale_y, width, height, threshold,
                 min_relative_person_area=.30):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    classes = np.asarray(classes, dtype=np.float32).reshape(-1)
    if not (np.isfinite(boxes).all() and np.isfinite(scores).all() and
            np.isfinite(classes).all() and np.array_equal(classes, np.rint(classes)) and
            (classes >= 0).all() and (classes <= 79).all()):
        raise ValueError("YOLO-X output contains invalid boxes, scores, or COCO classes")
    eligible = (classes == 0) & (scores >= threshold)
    boxes = boxes[eligible] / np.array([scale_x, scale_y, scale_x, scale_y])
    scores = scores[eligible]
    boxes = np.clip(boxes, 0, [width, height, width, height])
    sizes = boxes[:, 2:] - boxes[:, :2]
    valid = (sizes >= 4).all(axis=1)
    boxes, scores, sizes = boxes[valid], scores[valid], sizes[valid]
    if not len(boxes):
        return []
    xywh = np.concatenate((boxes[:, :2], sizes), axis=1)
    kept = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0., .45)).reshape(-1)
    if not len(kept):
        return []
    # Use apparent person area to disregard distant background detections.
    # A second person occupying 30% or more of the largest box blocks feedback.
    areas = sizes[:, 0] * sizes[:, 1]
    area_floor = min_relative_person_area * max(areas[kept])
    eligible = [index for index in kept if areas[index] >= area_floor]
    return [DetectorBox(tuple(float(v) for v in boxes[index]), float(scores[index]))
            for index in eligible[:2]]


def make_crop(rgb, box):
    x0, y0, x1, y1 = box.xyxy
    crop_h, crop_w, _ = POSE_SHAPE
    ratio = crop_w / crop_h
    width = max(x1 - x0, (y1 - y0) * ratio) * 1.25
    scale = crop_w / width
    center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
    transform = np.array([
        [scale, 0, crop_w / 2 - center_x * scale],
        [0, scale, crop_h / 2 - center_y * scale],
    ], dtype=np.float64)
    crop = cv2.warpAffine(rgb, transform, (crop_w, crop_h), flags=cv2.INTER_LINEAR)
    return crop, cv2.invertAffineTransform(transform)


def decode_pose(heatmap, inverse, width, height):
    if heatmap.shape != (64, 48, 17) or not np.isfinite(heatmap).all():
        raise ValueError("Expected finite HRNet NHWC heatmaps with shape 64×48×17")
    heat_height, heat_width, channels = heatmap.shape
    flattened = heatmap.reshape(-1, channels)
    indices = flattened.argmax(axis=0)
    points = {}
    for channel, (name, index) in enumerate(zip(COCO_ORDER, indices)):
        y, x = divmod(int(index), heat_width)
        refined_x, refined_y = float(x), float(y)
        if 0 < x < heat_width - 1 and 0 < y < heat_height - 1:
            refined_x += .25 * np.sign(heatmap[y, x + 1, channel] - heatmap[y, x - 1, channel])
            refined_y += .25 * np.sign(heatmap[y + 1, x, channel] - heatmap[y - 1, x, channel])
        image_x, image_y = inverse @ [refined_x * 4, refined_y * 4, 1]
        confidence = float(np.clip(flattened[index, channel], 0., 1.))
        if not (0 <= image_x < width and 0 <= image_y < height):
            confidence = 0.
        points[name] = {
            "x": float(np.clip(image_x, 0, width - 1)),
            "y": float(np.clip(image_y, 0, height - 1)),
            "confidence": confidence,
        }
    return points


class SoloTrack:
    """Conservative continuity token for an isolated person, with no recognition."""

    def __init__(self):
        self.previous = None
        self.serial = 0

    def update(self, box):
        old = self.previous
        self.previous = box
        if box is None:
            return None
        if old is None or self._discontinuous(old.xyxy, box.xyxy):
            self.serial += 1
        return f"solo-{self.serial}"

    @staticmethod
    def _discontinuous(old, new):
        ox0, oy0, ox1, oy1 = old
        nx0, ny0, nx1, ny1 = new
        center_shift = math.hypot((nx0 + nx1 - ox0 - ox1) / 2,
                                  (ny0 + ny1 - oy0 - oy1) / 2)
        max_shift = min(oy1 - oy0, ny1 - ny0) * .35
        return center_shift > max_shift


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class LiteRunner:
    """Reference CPU inference using native TFLite IO types and quantization."""

    def __init__(self, path, input_shape, output_shapes, threads):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError as error:
            raise RuntimeError("Install requirements-infer-host.txt for Mac CPU inference") from error
        self.session = Interpreter(model_path=str(path), num_threads=threads)
        self.session.allocate_tensors()
        (self.input,) = self.session.get_input_details()
        self.outputs = self.session.get_output_details()
        if tuple(self.input["shape"]) != (1, *input_shape) or self.input["dtype"] != np.uint8:
            raise ValueError("Unexpected TFLite input tensor")
        if tuple(tuple(out["shape"]) for out in self.outputs) != output_shapes:
            raise ValueError("Unexpected TFLite output layouts")

    def run(self, tensor):
        self.session.set_tensor(self.input["index"], tensor[None])
        start = time.perf_counter_ns()
        self.session.invoke()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        decoded = []
        for item in self.outputs:
            raw = self.session.get_tensor(item["index"]).astype(np.float32)
            scale, offset = item["quantization"]
            decoded.append((raw - offset) * scale if scale else raw)
        return decoded, elapsed

    def close(self):
        self.session = None


def _temperatures():
    values = {}
    for sensor in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            values[sensor.name] = {
                "type": (sensor / "type").read_text().strip(),
                "raw_millidegree_c": int((sensor / "temp").read_text()),
            }
        except (OSError, ValueError):
            continue
    return values


def _fresh_file(path, label):
    path = path.resolve(strict=True)
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"{label} must be a nonempty local file: {path}")
    return path


def _positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True, help="EE416 baseline yolox.tflite")
    parser.add_argument("--pose", type=Path, required=True, help="EE416 baseline hrnet_pose.tflite")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--backend", choices=("cpu", "htp"), default="cpu")
    parser.add_argument("--runtime", choices=("imsdk", "litert"),
                        default="imsdk" if sys.platform == "linux" else "litert")
    parser.add_argument("--threads", type=_positive, default=4)
    parser.add_argument("--warmup", type=int, default=15, help="First N decoded frames excluded from timing summary")
    parser.add_argument("--limit", type=_positive, help="Process at most N frames")
    parser.add_argument("--delegate", default="libQnnTFLiteDelegate.so")
    parser.add_argument("--person-threshold", type=float, default=.4)
    parser.add_argument("--min-relative-person-area", type=float, default=.30,
                        help="Treat smaller boxes as background. Set 0 for the all-people ablation.")
    args = parser.parse_args(argv)
    if args.warmup < 0 or not 0 < args.person_threshold <= 1:
        parser.error("warmup must be nonnegative and person threshold in (0,1]")
    if not 0 <= args.min_relative_person_area <= 1:
        parser.error("relative person area must be in [0,1]")
    if args.runtime == "imsdk" and args.limit is not None:
        parser.error("Use a short H.264 MP4 on IMSDK. --limit applies to local LiteRT runs.")
    if args.runtime == "imsdk" and args.threads > 4:
        parser.error("qtimltflite supports at most four CPU threads")
    if args.backend == "htp" and args.runtime != "imsdk":
        parser.error("HTP requires the RUBIK Pi IMSDK runtime")
    return args


FIELDS = (
    "frame", "timestamp_ms", "warmup", "detector_ms", "pose_ms", "pipeline_ms",
    "detections", "detector_input_sha256", "pose_input_sha256",
)


def _process_frames(capture, detector, estimator, traces, metrics, args):
    previous_ms = -1.
    track = SoloTrack()
    frame_count = pose_frames = stable_frames = 0
    stable_ms = 0.
    cv2.setNumThreads(1)
    while args.limit is None or frame_count < args.limit:
        start_frame = time.perf_counter_ns()
        ok, bgr = capture.read()
        if not ok:
            break
        timestamp = round(float(capture.get(cv2.CAP_PROP_POS_MSEC)), 6)
        if not math.isfinite(timestamp) or timestamp < 0 or timestamp <= previous_ms:
            raise ValueError("Video has missing/non-monotonic presentation timestamps. "
                             "Normalize to a local CFR MP4 before retrying.")
        previous_ms = timestamp
        height, width = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        det_input, scale_x, scale_y = make_detector_input(rgb)
        (boxes, scores, classes), detector_ms = detector.run(det_input)
        detections = decode_boxes(boxes, scores, classes, scale_x, scale_y, width, height,
                                  args.person_threshold, args.min_relative_person_area)

        people = []
        pose_ms = pose_hash = ""
        if len(detections) == 1:
            person = detections[0]
            identity = track.update(person)
            crop, inverse = make_crop(rgb, person)
            (heatmaps,), pose_ms = estimator.run(crop)
            points = decode_pose(heatmaps[0], inverse, width, height)
            people = [{"person_id": identity, "keypoints": points}]
            pose_hash = hashlib.sha256(crop).hexdigest()
            pose_frames += 1
        else:
            track.update(None)
            people = [{"person_id": f"ambiguous-{index}", "keypoints": {}}
                      for index in range(len(detections))]
        row = {
            "schema_version": 1, "timestamp_ms": timestamp, "width": width, "height": height,
            "model": MODEL, "backend": args.backend, "people": people,
            "coordinate_system": "source_pixels_xy",
        }
        traces.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        det_hash = hashlib.sha256(det_input).hexdigest()
        pipeline_ms = (time.perf_counter_ns() - start_frame) / 1e6
        warmup = frame_count < args.warmup
        metrics.writerow({
            "frame": frame_count, "timestamp_ms": timestamp, "warmup": int(warmup),
            "detector_ms": detector_ms, "pose_ms": pose_ms, "pipeline_ms": pipeline_ms,
            "detections": len(detections), "detector_input_sha256": det_hash,
            "pose_input_sha256": pose_hash,
        })
        if not warmup:
            stable_frames += 1
            stable_ms += pipeline_ms
        frame_count += 1
    if not frame_count:
        raise ValueError("Video has no decodable frames")
    return {
        "frames": frame_count, "single_person_pose_frames": pose_frames,
        "measured_frames": stable_frames,
        "steady_pipeline_fps": 1000 * stable_frames / stable_ms if stable_ms else None,
    }


def infer(args):
    video = _fresh_file(args.video, "video")
    detector_path = _fresh_file(args.detector, "detector")
    pose_path = _fresh_file(args.pose, "pose")
    model_hashes = {"detector_sha256": sha256(detector_path), "pose_sha256": sha256(pose_path)}
    if model_hashes != {"detector_sha256": DETECTOR_SHA, "pose_sha256": POSE_SHA}:
        raise ValueError("Unsupported model bytes: expected the checked EE416 A2 baseline TFLite pair")
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "machine": platform.machine(),
        "video_name": video.name, "video_sha256": sha256(video), **model_hashes,
        "python_version": platform.python_version(), "opencv_version": cv2.__version__,
        "model": MODEL, "backend_requested": args.backend, "runtime": args.runtime,
        "configured_cpu_threads": args.threads if args.backend == "cpu" else None,
        "warmup_frames": args.warmup, "limit_frames": args.limit,
        "model_timing_boundary": ("qtimltflite sink-pad to src-pad, includes plugin overhead"
                                  if args.runtime == "imsdk" else "LiteRT Interpreter.invoke"),
        "pipeline_timing_boundary": "OpenCV read through JSONL write and input hashing, without dashboard or overlay",
        "htp_delegate_library": args.delegate if args.backend == "htp" else None,
        "thermal_before": _temperatures(), "person_threshold": args.person_threshold,
        "min_relative_person_area": args.min_relative_person_area,
        "timestamp_method": "OpenCV FFmpeg presentation milliseconds",
    }
    board_model = Path("/proc/device-tree/model")
    if board_model.is_file():
        metadata["board_model"] = board_model.read_text().strip("\x00\n")

    if args.runtime == "imsdk":
        from .imsdk import run_video
        return run_video(args, video, detector_path, pose_path, metadata)

    with ExitStack() as close:
        capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
        close.callback(capture.release)
        if not capture.isOpened():
            raise ValueError("OpenCV FFmpeg cannot open the local video")
        detector = LiteRunner(detector_path, DETECTOR_SHAPE, DETECTOR_OUTPUTS, args.threads)
        close.callback(detector.close)
        estimator = LiteRunner(pose_path, POSE_SHAPE, POSE_OUTPUTS, args.threads)
        close.callback(estimator.close)
        traces = close.enter_context((args.output / "poses.jsonl").open("x", encoding="utf-8"))
        timing = close.enter_context((args.output / "timings.csv").open("x", encoding="utf-8", newline=""))
        metrics = csv.DictWriter(timing, fieldnames=FIELDS)
        metrics.writeheader()
        result = _process_frames(capture, detector, estimator, traces, metrics, args)
    metadata.update(result)
    metadata["thermal_after"] = _temperatures()
    metadata["runner_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    metadata["htp_evidence"] = ("Require independent confirmation of QNN node delegation in stderr "
                                "for both models; a requested backend is insufficient"
                                if args.backend == "htp" else None)
    metadata["trace_sha256"] = sha256(args.output / "poses.jsonl")
    metadata["timings_sha256"] = sha256(args.output / "timings.csv")
    with (args.output / "run.json").open("x", encoding="utf-8") as summary:
        json.dump(metadata, summary, indent=2, allow_nan=False)
        summary.write("\n")
    return metadata


def main(argv=None):
    args = parse_args(argv)
    try:
        summary = infer(args)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"EdgeForm inference failed: {error}", file=sys.stderr)
        return 1
    print(f"{summary['frames']} frames, {summary['single_person_pose_frames']} with one detected person\n"
          f"Run evidence: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
