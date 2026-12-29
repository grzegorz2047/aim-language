"""DirectML control for the reduction order of a single constant W_down @ h."""

from hashlib import sha256

import numpy as np

from tools.qwen4 import dml_options as dml, probe_expert_gpu as expert, probe_matmul as matmul


def down_control(weights, perm, device, directory):
    """Reorder target columns and the same coordinates of h, without sign flips.

    perm maps target neurons to base neurons. Every order gets a fresh session,
    including a repeat of the original order. Integer controls have an exact
    INT32 reference and all possible partial sums fit exactly in FP32.
    """
    w = weights.get("down") if isinstance(weights, dict) else None
    if (type(w) is not np.ndarray or w.dtype != np.float32 or w.ndim != 2 or not w.size
            or not np.isfinite(w).all() or w.shape[1] * 64 > 2**24):
        raise ValueError("Expected a finite FP32 down matrix within the exact integer control limit")
    w = np.ascontiguousarray(w)
    hidden = w.shape[1]
    perm = np.asarray(perm)
    identity = np.arange(hidden)
    if (perm.shape != (hidden,) or perm.dtype.kind not in "iu"
            or not np.array_equal(np.sort(perm), identity)):
        raise ValueError("Expected a target-to-base permutation")
    rng = np.random.default_rng(expert.SEED)
    orders = dict(original=None, identity=identity, aligned=np.argsort(perm),
                  reversed=identity[::-1], random=rng.permutation(hidden))
    samples = 8

    def run(blob, feeds, *, output_shape):
        return dml.evaluate_graph(blob, feeds, device, directory, output_shape=output_shape)

    def evaluate(matrix, inputs, dtype):
        reference = inputs.astype(dtype) @ matrix.astype(dtype).T
        results = {}
        for label, order in orders.items():
            a = matrix if order is None else np.ascontiguousarray(matrix[:, order])
            x = inputs if order is None else np.ascontiguousarray(inputs[:, order])
            out, kernels = matmul.projection(a, x, 1, False, True, run)
            if label == "original":
                original = out
            row = dict(compared=out.size, different=matmul.differences(original, out),
                       max_abs=float(np.abs(original.astype("f8") - out).max()), kernels=kernels,
                       output_sha256=sha256(out).hexdigest(), inputs_sha256=sha256(x).hexdigest(),
                       weights_sha256=sha256(a).hexdigest())
            if dtype == np.int32:
                row["vs_int32"] = int(np.count_nonzero(out != reference))
            else:
                row["vs_fp64"] = expert.fp64_errors(reference, out)
            results[label] = row
        return results

    h = rng.uniform(-.25, .25, (samples, hidden)).astype("f4")
    real = evaluate(w, h, np.float64)
    integers = rng.integers(-8, 9, size=w.shape).astype("f4")
    vectors = rng.integers(-8, 9, size=h.shape).astype("f4")
    integers[0] = vectors[0] = 8
    control = evaluate(integers, vectors, np.int32)
    return dict(provider=dml.gpu.PROVIDER, device=device, seed=expert.SEED, shape=list(w.shape),
                samples=samples, batch=1, synthetic_inputs=True, real=real, integer=control,
                reference_stable=all(group["identity"]["different"] == 0 for group in (real, control)),
                integer_exact=all(row["vs_int32"] == 0 for row in control.values()),
                optimization_accepted=False)
