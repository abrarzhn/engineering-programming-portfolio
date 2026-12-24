"""Single-buffer calls through the board's Qualcomm GStreamer inference plugin."""

from math import prod
import re
from time import perf_counter_ns


DELEGATE_NODES = re.compile(
    r"Replacing\s+(\d+)\s+out of\s+(\d+)\s+node\(s\) with delegate\s+"
    r"\(TfLiteQnnDelegate\)"
)
PLUGIN_NODES = {"detector": 317, "pose": 518}
PERFORMANCE = re.compile(
    r"qtimltflite[^\n]*<(detector|pose)>\s+(?:"
    r"Execute took\s+[\d.]+ ms|Performance time[^\n]*?HW utilization:\s*(\w+))"
)


def input_caps(shape):
    dimensions = ", ".join(map(str, (1, *shape)))
    return (
        "neural-network/tensors,type=(string)UINT8,rate=(fraction)30/1,"
        f"dimensions=(int)< < {dimensions} > >"
    )


def transport_caps_and_chain(shape, transport):
    """Use video conversion when the installed SDK requires vendor input pools."""
    if transport == "direct":
        return input_caps(shape), ""
    if transport == "converter":
        height, width, _ = shape
        caps = f"video/x-raw,format=RGB,width={width},height={height},framerate=30/1"
        chain = ("! videoconvert ! video/x-raw,format=NV12 "
                 "! qtimlvconverter ! neural-network/tensors,type=UINT8 ")
        return caps, chain
    raise ValueError(f"Unknown Qualcomm input transport {transport}")


def output_shapes_from_caps(caps):
    if not caps.startswith("neural-network/tensors,") or "type=(string)FLOAT32" not in caps:
        raise ValueError(f"Unexpected output tensor caps: {caps}")
    dimensions = caps.split("dimensions=", 1)[-1]
    return tuple(
        tuple(map(int, re.findall(r"\(int\)(\d+)", inner)))
        for inner in re.findall(r"<\s*([^<>]+?)\s*>", dimensions)
    )


def verify_plugin_counts(log, calls):
    actual = {tuple(map(int, match)) for match in DELEGATE_NODES.findall(log)}
    expected = {(nodes, nodes) for nodes in PLUGIN_NODES.values()}
    if actual != expected:
        raise ValueError(f"Expected both fully delegated QNN models, found {sorted(actual)}")
    if re.search(r"retrying\s+\d+\s*/|Failed to execute inference", log, re.IGNORECASE):
        raise ValueError("qtimltflite reported an inference retry or failure")
    performance = PERFORMANCE.findall(log)
    for name, expected_calls in calls.items():
        observed = [hardware for stage, hardware in performance if stage == name]
        if len(observed) != expected_calls or any(hardware not in {"", "NPU"} for hardware in observed):
            raise ValueError(f"{name}: expected {expected_calls} successful qtimltflite transform log rows, "
                             f"found {len(observed)} with hardware {sorted(set(observed))}")
    return {name: {"delegated_nodes": nodes, "successful_transforms": calls[name]}
            for name, nodes in PLUGIN_NODES.items()}


class GstRunner:
    """Match each submitted source PTS with one completed tensor buffer.

    The runner is single-threaded at its public entry point. GStreamer calls
    the probes from its streaming thread before returning the sample.
    """

    def __init__(self, path, input_shape, output_shapes, delegate, stage, *, transport="converter"):
        caps, upstream = transport_caps_and_chain(input_shape, transport)
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        self.gst = Gst
        self.stage = stage
        self.input_shape = input_shape
        self.output_shapes = output_shapes
        self.output_lengths = [prod(shape) * 4 for shape in output_shapes]
        self.frame = None
        self.active = None
        self.record = None
        self.fault = None
        self.calls = []
        self.caps = None
        self.pipeline = Gst.parse_launch(
            "appsrc name=input format=time is-live=true block=true "
            "max-buffers=1 max-bytes=0 max-time=0 " +
            upstream + f"! qtimltflite name={stage} "
            "! appsink name=output sync=false async=false max-buffers=1 drop=false "
            "enable-last-sample=false wait-on-eos=false"
        )
        self.source = self.pipeline.get_by_name("input")
        self.output = self.pipeline.get_by_name("output")
        self.output.set_property("caps", Gst.Caps.from_string("neural-network/tensors,type=FLOAT32"))
        self.bus = self.pipeline.get_bus()
        inference = self.pipeline.get_by_name(stage)
        self.source.set_property("caps", Gst.Caps.from_string(caps))
        inference.set_property("model", str(path))
        Gst.util_set_object_arg(inference, "delegate", "external")
        inference.set_property("external-delegate-path", delegate)
        inference.set_property("external-delegate-options", Gst.Structure.new_from_string(
            "QNNExternalDelegate,backend_type=(string)htp;"
        ))
        if inference.get_property("delegate").value_nick != "external":
            raise RuntimeError(f"{stage}: qtimltflite refused the external delegate")
        self.input_pad = inference.get_static_pad("sink")
        self.input_pad.add_probe(Gst.PadProbeType.BUFFER, self._probe, "input")
        inference.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, self._probe, "output")
        try:
            if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                self._raise_bus_error("could not enter PLAYING")
        except Exception:
            self.close()
            raise

    def _probe(self, _pad, info, label):
        stamp = perf_counter_ns()
        frame = info.get_buffer()
        if self.active is None or frame.pts != self.active or label in self.record:
            self.fault = f"{label} probe saw an unsolicited, duplicate, or wrong-PTS buffer"
            return self.gst.PadProbeReturn.DROP
        self.record[label] = stamp
        return self.gst.PadProbeReturn.OK

    def _raise_bus_error(self, reason):
        message = self.bus.pop_filtered(self.gst.MessageType.ERROR)
        if message:
            error, debug = message.parse_error()
            raise RuntimeError(f"{self.stage}: {reason}: {error.message}\n{debug}")
        raise RuntimeError(f"{self.stage}: {reason}")

    def begin_frame(self, index, timestamp_ms):
        self.frame = (index, round(timestamp_ms * 1_000_000))

    def run(self, tensor):
        import numpy as np

        if self.frame is None or self.active is not None or self.fault:
            raise RuntimeError(f"{self.stage}: no new frame or the active stream has failed")
        if tensor.shape != self.input_shape or tensor.dtype != np.uint8:
            raise ValueError(f"{self.stage}: expected {self.input_shape} UINT8")
        index, pts = self.frame
        if self.calls and (index <= self.calls[-1]["frame_index"] or pts <= self.calls[-1]["pts_ns"]):
            raise ValueError(f"{self.stage}: model calls must advance frame and source PTS")
        self.active, self.record = pts, {}
        raw = tensor.tobytes(order="C")
        buffer = self.gst.Buffer.new_allocate(None, len(raw), None)
        if buffer.fill(0, raw) != len(raw):
            raise RuntimeError(f"{self.stage}: could not populate the tensor buffer")
        buffer.pts = pts
        buffer.duration = self.gst.SECOND // 30
        pushed = self.source.emit("push-buffer", buffer)
        if pushed != self.gst.FlowReturn.OK:
            self._raise_bus_error(f"appsrc failed with {pushed.value_nick}")
        sample = self.output.emit("try-pull-sample", 15 * self.gst.SECOND)
        if sample is None:
            self._raise_bus_error(self.fault or "no appsink output within 15 seconds")
        result = sample.get_buffer()
        if self.fault or result.pts != pts or self.record.keys() != {"input", "output"}:
            raise RuntimeError(f"{self.stage}: appsink PTS / input-output probe mismatch: {self.fault}")
        if self.caps is None:
            self.caps = sample.get_caps().to_string()
            if output_shapes_from_caps(self.caps) != self.output_shapes:
                raise ValueError(f"{self.stage}: unexpected negotiated output caps {self.caps}")
        if result.get_size() != sum(self.output_lengths):
            raise ValueError(f"{self.stage}: FLOAT32 output byte count disagrees with tensor caps")
        outputs = []
        offset = 0
        for size, shape in zip(self.output_lengths, self.output_shapes):
            values = result.extract_dup(offset, size)
            outputs.append(np.frombuffer(values, dtype="<f4").reshape(shape))
            offset += size
        elapsed = (self.record["output"] - self.record["input"]) / 1e6
        self.calls.append({"frame_index": index, "pts_ns": pts, "model_pad_ms": elapsed})
        self.frame = self.active = self.record = None
        return tuple(outputs), elapsed

    def finish(self):
        if self.fault or self.active is not None:
            raise RuntimeError(f"{self.stage}: unresolved invocation on end of stream")
        if self.source.emit("end-of-stream") != self.gst.FlowReturn.OK:
            self._raise_bus_error("appsrc could not submit EOS")
        message = self.bus.timed_pop_filtered(
            10 * self.gst.SECOND, self.gst.MessageType.EOS | self.gst.MessageType.ERROR
        )
        if message is None:
            raise RuntimeError(f"{self.stage}: appsink did not terminate at EOS")
        if message.type == self.gst.MessageType.ERROR:
            error, debug = message.parse_error()
            raise RuntimeError(f"{self.stage}: EOS error: {error.message}\n{debug}")
        if self.fault or self.output.emit("try-pull-sample", 0) is not None:
            raise RuntimeError(f"{self.stage}: unsolicited buffer at end of stream")

    def close(self):
        self.pipeline.set_state(self.gst.State.NULL)
