"""Transport checks independent of the Qualcomm board."""

import unittest

from scheduling.tensor_runtime import (
    input_caps, output_shapes_from_caps, transport_caps_and_chain, verify_plugin_counts,
)


class TensorRuntimeTest(unittest.TestCase):
    def test_caps_carry_single_nhwc_batch(self):
        self.assertEqual(input_caps((256, 192, 3)),
                         "neural-network/tensors,type=(string)UINT8,rate=(fraction)30/1,"
                         "dimensions=(int)< < 1, 256, 192, 3 > >")

    def test_converter_accepts_unpadded_model_sized_rgb_before_nv12(self):
        caps, graph = transport_caps_and_chain((256, 192, 3), "converter")
        self.assertEqual(caps, "video/x-raw,format=RGB,width=192,height=256,framerate=30/1")
        self.assertIn("! videoconvert ! video/x-raw,format=NV12 ! qtimlvconverter", graph)
        with self.assertRaises(ValueError):
            transport_caps_and_chain((256, 192, 3), "unsupported")

    def test_detector_outputs_keep_board_tensor_order(self):
        caps = ("neural-network/tensors, type=(string)FLOAT32, dimensions=(int)"
                "< < (int)1, (int)8400, (int)4 >, < (int)1, (int)8400 >,"
                " < (int)1, (int)8400 > >, rate=(fraction)15/1")
        self.assertEqual(output_shapes_from_caps(caps), ((1, 8400, 4), (1, 8400), (1, 8400)))
        with self.assertRaises(ValueError):
            output_shapes_from_caps(caps.replace("FLOAT32", "UINT8"))

    def test_plugin_receipts_require_full_delegation_and_matching_invocations(self):
        logs = ("VERBOSE: Replacing 317 out of 317 node(s) with delegate (TfLiteQnnDelegate) node\n"
                "VERBOSE: Replacing 518 out of 518 node(s) with delegate (TfLiteQnnDelegate) node\n"
                "0:00 LOG qtimltflite mltflite.c:<detector> Performance time 16.042 ms, HW utilization: NPU\n"
                "0:01 LOG qtimltflite mltflite.c:<pose> Performance time 19.512 ms, HW utilization: NPU\n")
        self.assertEqual(verify_plugin_counts(logs, {"detector": 1, "pose": 1}), {
            "detector": {"delegated_nodes": 317, "successful_transforms": 1},
            "pose": {"delegated_nodes": 518, "successful_transforms": 1},
        })
        vendor_log = logs.replace("Performance time 16.042 ms, HW utilization: NPU",
                                  "Execute took 16.042 ms").replace(
            "Performance time 19.512 ms, HW utilization: NPU", "Execute took 19.512 ms"
        )
        self.assertEqual(verify_plugin_counts(vendor_log, {"detector": 1, "pose": 1}),
                         verify_plugin_counts(logs, {"detector": 1, "pose": 1}))
        for bad in (logs.replace("317 out", "316 out"), logs.replace("Performance", "Debug", 1),
                    logs.replace("NPU", "CPU", 1), logs + " Failed to execute inference, retrying 1/3!"):
            with self.subTest(log=bad), self.assertRaises(ValueError):
                verify_plugin_counts(bad, {"detector": 1, "pose": 1})


if __name__ == "__main__":
    unittest.main()
