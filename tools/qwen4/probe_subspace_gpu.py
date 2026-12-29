"""Profile three subspace representations against a repeated DirectML MatMul.

The RAM control restores the original weights before the same reduction. Its
dense bit correction has the full byte cost of the target matrix. No timing
or compression claim is inferred from this diagnostic.
"""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
import onnxruntime as ort

from tools import bench_onnx_gpu25 as gpu
from tools.qwen4 import dml_options as dml


SEED = 2506


def _graph(weight, basis=None, residual=None):
    rows, width = weight.shape[0], (weight if basis is None else basis).shape[1]
    constants = [numpy_helper.from_array(weight, "w")]
    nodes = []
    x = "x"
    if basis is not None:
        constants.append(numpy_helper.from_array(basis, "basis"))
        nodes.append(helper.make_node("MatMul", ["basis", "x"], ["z"]))
        x = "z"
    nodes.append(helper.make_node("MatMul", ["w", x], ["y" if residual is None else "p"]))
    if residual is not None:
        constants.append(numpy_helper.from_array(residual, "residual"))
        nodes.extend([helper.make_node("MatMul", ["residual", "x"], ["r"]),
                      helper.make_node("Add", ["p", "r"], ["y"])])
    port = helper.make_tensor_value_info
    graph = helper.make_graph(nodes, "subspace", [port("x", T.FLOAT, [width, 1])],
                              [port("y", T.FLOAT, [rows, 1])], constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _external_profile(weight, feeds, device, directory):
    # dml.evaluate_graph deliberately rejects external locations. Construct
    # only our own placeholder here and bind its named FP32 value in memory.
    model = onnx.ModelProto.FromString(_graph(weight))
    w, = model.graph.initializer
    w.ClearField("raw_data")
    w.data_location = T.EXTERNAL
    w.external_data.add(key="location", value="aim-memory-subspace.bin")
    w.external_data.add(key="length", value=str(weight.nbytes))
    if gpu.PROVIDER not in ort.get_available_providers():
        raise RuntimeError("DirectML is unavailable")
    with gpu._profile_directory(directory) as tmp:
        opt = ort.SessionOptions()
        opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opt.enable_mem_pattern = gpu.ENABLE_MEM_PATTERN
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opt.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        opt.add_session_config_entry("ep.dml.enable_graph_capture", "0")
        opt.add_session_config_entry(dml._FUSION, "0")
        opt.enable_profiling = True
        opt.profile_file_prefix = str(tmp / "trace")
        held = ort.OrtValue.ortvalue_from_numpy(weight)
        opt.add_external_initializers(["w"], [held])
        session = ort.InferenceSession(model.SerializeToString(), sess_options=opt, enable_fallback=False,
                                       read_config_from_model=False,
                                       providers=[(gpu.PROVIDER, {"device_id": str(device), dml._META: "false"})])
        try:
            session.disable_fallback()
            if session.get_providers()[:1] != [gpu.PROVIDER]:
                raise RuntimeError("DirectML was not selected")
            results = []
            for feed in feeds:
                y, = session.run(None, feed)
                results.append(y.copy())
        finally:
            try:
                path = session.end_profiling()
            finally:
                del session, held
        kernels = gpu._gpu_kernels(json.loads(Path(path).read_text("utf-8")), len(feeds))
    return np.stack(results), kernels


def _metrics(reference, output, kernels):
    a, b = reference.astype("f8"), output.astype("f8")
    norm = np.sqrt(np.sum(a * a))
    delta = a - b
    different = int(np.count_nonzero(reference.view("u4") != output.view("u4")))
    return dict(sha256=sha256(output).hexdigest(), kernels=kernels, compared=reference.size,
                different=different, max_abs=float(np.abs(delta).max()),
                relative_l2=float(np.sqrt(np.sum(delta * delta)) / norm) if norm else None)


def gpu_control(target, basis, device, directory):
    """Test 16 single columns with FP32 weights and orthonormal basis rows."""
    if type(device) is not int or device < 0:
        raise ValueError("Expected a nonnegative DirectML device index")
    for a in (target, basis):
        if (not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype != np.float32
                or min(a.shape) <= 0 or max(a.shape) > 4096 or not np.isfinite(a).all()):
            raise ValueError("Expected finite nonempty FP32 matrices up to 4096 by 4096")
    rows, width = target.shape
    k = basis.shape[0]
    if basis.shape[1] != width or k > width:
        raise ValueError("Incompatible subspace dimensions")
    target, basis = map(np.ascontiguousarray, (target, basis))
    with np.errstate(over="raise", invalid="raise"):
        gram = basis @ basis.T
        gram.flat[::k+1] -= 1
        deviation = float(np.abs(gram).max())
        if not deviation <= 5e-5:
            raise ValueError("Expected orthonormal basis rows")
        coeff = target @ basis.T
        projected = coeff @ basis
        residual = target - projected
        reconstructed = projected + residual
    if not all(np.isfinite(a).all() for a in (coeff, residual, reconstructed)):
        raise ValueError("Non-finite decomposition")
    correction = reconstructed.view("u4") ^ target.view("u4")
    exact = (reconstructed.view("u4") ^ correction).view("f4")
    if not np.array_equal(exact.view("u4"), target.view("u4")):
        raise ValueError("Wrong reconstructed FP32 bits")

    samples = np.random.default_rng(SEED).uniform(-.25, .25, (16, width, 1)).astype("f4")
    feeds = [{"x": x} for x in samples]
    original = _graph(target)
    report = dict(ort=ort.__version__, provider=gpu.PROVIDER, device=device, seed=SEED,
                  samples=len(samples), batch=1, synthetic_inputs=True, shape=list(target.shape),
                  rank=k, max_gram_error=deviation, inputs_sha256=sha256(samples).hexdigest(),
                  target_sha256=sha256(target).hexdigest(), basis_sha256=sha256(basis).hexdigest(),
                  exact_sha256=sha256(exact).hexdigest(), weight_corrections=int(np.count_nonzero(correction)),
                  dense_xor_bytes=correction.nbytes, coefficient_bytes=coeff.nbytes,
                  basis_bytes=basis.nbytes, residual_bytes=residual.nbytes, target_bytes=target.nbytes,
                  optimization_accepted=False, scope="Isolated FP32 MatMul. Dense XOR restores weight bits "
                  "on the host before binding the exact constant. No compression or timing claim.")
    for name, blob in (("original", original), ("repeat", original),
                       ("projected", _graph(coeff, basis)), ("residual", _graph(coeff, basis, residual)),
                       ("exact", None)):
        if blob is None:
            out, kernels = _external_profile(exact, feeds, device, directory)
        else:
            out, kernels = dml.evaluate_graph(blob, feeds, device, directory, output_shape=(rows, 1))
        if (out.shape != (len(samples), rows, 1) or out.dtype != np.float32
                or not np.isfinite(out).all() or not kernels):
            raise ValueError(f"Invalid DirectML result for {name}")
        if name == "original":
            reference = out
        report[name] = _metrics(reference, out, kernels)
    report["reference_stable"] = report["repeat"]["different"] == 0
    report["exact_verified"] = report["reference_stable"] and report["exact"]["different"] == 0
    return report
