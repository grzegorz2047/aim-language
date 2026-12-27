"""Example local writer adapter using the included notice.onnx. No AIM import."""
import json
import sys

import numpy as np
import onnxruntime as ort


def draft(path, request):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    model = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    out, length, status, _ = model.run(None, {"input": np.array([request["row"]], dtype=np.uint8)})
    return "" if status[0] else out[0, :length[0]].tobytes().decode("utf8")


if __name__ == "__main__":
    print(json.dumps(draft(sys.argv[1], json.load(sys.stdin)["request"])))
