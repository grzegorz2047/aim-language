"""DirectML correctness probes for the FP32 graphs from probe_expert_gpu.

Run metacommand_control once before varying the two switches independently.
Allowing fusion or metacommands does not guarantee their use by a driver.
"""

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from tools import bench_onnx_gpu25 as gpu


_FUSION = "ep.dml.disable_graph_fusion"
_META = "disable_metacommands"


def _session(blob, device, meta, disable_graph_fusion, profile=None):
    if not isinstance(blob, bytes) or type(device) is not int or device < 0:
        raise ValueError("Expected inline ONNX bytes and a nonnegative DirectML device index.")
    gpu._require_inline(onnx.ModelProto.FromString(blob))
    if gpu.PROVIDER not in ort.get_available_providers():
        raise RuntimeError("DirectML is unavailable.")
    opt = ort.SessionOptions()
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opt.enable_mem_pattern = gpu.ENABLE_MEM_PATTERN
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    # ORT 1.24.4 registers the DML graph transformer independently of ORT_DISABLE_ALL.
    opt.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    opt.add_session_config_entry("ep.dml.enable_graph_capture", "0")
    opt.add_session_config_entry(_FUSION, "1" if disable_graph_fusion else "0")
    if profile is not None:
        opt.enable_profiling = True
        opt.profile_file_prefix = str(profile)
    # The Python constructor itself may retry a failed EP initialization. Disable
    # that path before construction as well as disabling fallback on subsequent runs.
    s = ort.InferenceSession(blob, sess_options=opt, enable_fallback=False, read_config_from_model=False,
                             providers=[(gpu.PROVIDER, {"device_id": str(device), _META: meta})])
    s.disable_fallback()
    if s.get_providers()[:1] != [gpu.PROVIDER]:
        raise RuntimeError("DirectML was not selected.")
    return s


def metacommand_control(blob, device):
    """Prove that the provider parses this option. Never accept a generic EP error."""
    invalid = "invalid_boolean"
    try:
        _session(blob, device, invalid, False)
    except Exception as exc:
        # microsoft/onnxruntime 2d924974ef, dml_provider_factory.cc, ParseBoolean.
        if f"key '{_META}' should be 'True' or 'False'" not in str(exc):
            raise
        return dict(recognized=True, invalid_value=invalid, error=str(exc))
    raise RuntimeError("DirectML accepted an invalid disable_metacommands value.")


def evaluate_graph(blob, feeds, device, directory, *, disable_metacommands=False,
                   disable_graph_fusion=False, output_shape=None):
    """Return stacked FP32 outputs (columns by default) and kernel labels from the same runs."""
    if type(disable_metacommands) is not bool or type(disable_graph_fusion) is not bool:
        raise ValueError("Both DirectML switches must be booleans.")
    if output_shape is not None and (not isinstance(output_shape, tuple) or len(output_shape) != 2
                                     or any(type(n) is not int or n <= 0 for n in output_shape)):
        raise ValueError("output_shape must be a positive (rows, cols) tuple.")
    outputs = []
    with gpu._profile_directory(directory) as tmp:
        s = _session(blob, device, "true" if disable_metacommands else "false",
                     disable_graph_fusion, tmp / "trace")
        try:
            for feed in feeds:
                y, = s.run(None, feed)
                if y.dtype != np.float32 or y.ndim != 2 or not y.size or not np.isfinite(y).all():
                    raise ValueError("Expected a finite nonempty FP32 matrix.")
                if (y.shape[1] != 1 if output_shape is None else y.shape != output_shape):
                    raise ValueError(f"Unexpected output shape {y.shape}.")
                outputs.append(y.copy())
            if not outputs:
                raise ValueError("Expected at least one expert input.")
        finally:
            try:
                path = s.end_profiling()
            finally:
                del s
        kernels = gpu._gpu_kernels(json.loads(Path(path).read_text("utf8")), len(outputs))
    if disable_graph_fusion and any("DmlFusedNode" in name for name in kernels):
        raise RuntimeError("DmlFusedNode execution despite the graph fusion switch.")
    return np.stack(outputs), kernels
