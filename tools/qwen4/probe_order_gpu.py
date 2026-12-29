"""DirectML control for one target SwiGLU, using synthetic inputs.

The AIM reconstruction must match every original weight bit before testing.
The two diagnostic layouts change the order of the hidden units of the same
target, never the input or output coordinates. Neither is used as an optimization.
"""

from hashlib import sha256

import numpy as np

from tools.qwen4 import probe_bound_expert as bound, probe_expert_gpu as expert


def _matrices(weights):
    matrices = {key: np.ascontiguousarray(value) for key, value in weights.items()}
    for a in bound.external_expert._arrays(matrices):
        if not np.isfinite(a).all():
            raise ValueError("Non-finite SwiGLU weight")
    return matrices


def _ordering(perm, signs, hidden):
    perm, signs = np.asarray(perm), np.asarray(signs)
    if (perm.shape != (hidden,) or perm.dtype.kind not in "iu"
            or signs.shape != (hidden,) or signs.dtype.kind not in "iuf"
            or not np.all((signs == 1) | (signs == -1))):
        raise ValueError("Expected one integer index and a sign of +1 or -1 per target neuron")
    # perm maps target -> base. Gather target rows in increasing base order.
    order = np.argsort(perm)
    if not np.array_equal(perm[order], np.arange(hidden)):
        raise ValueError("Target-to-base indices are not a permutation")
    return order, signs[order].astype(np.float32)


def _reorder(weights, order, signs=None):
    gate = weights["gate"][order]
    up = weights["up"][order]
    down = np.ascontiguousarray(weights["down"][:, order])
    if signs is not None:
        up *= signs[:, None]
        down *= signs[None, :]
    return dict(gate=gate, up=up, down=down)


def _difference(reference, output, kernels, stable):
    if reference.shape != output.shape or output.dtype != np.float32 or not np.isfinite(output).all():
        raise ValueError("Invalid DirectML control result")
    delta = reference.view("u4") != output.view("u4")
    different = int(np.count_nonzero(delta))
    return dict(compared=reference.size, different=different, kernels=kernels,
                matches_original=(different == 0 if stable else None),
                max_abs=float(np.abs(reference.astype("f8") - output).max()),
                reference_sha256=sha256(reference).hexdigest(),
                candidate_sha256=sha256(output).hexdigest())


def compare_order(original, restored, perm, signs, device, directory):
    """Check bound AIM weights and two embedded controls against the GGML target.

    perm[i] is the base slot for target neuron i. signs[i] applies to both
    its up row and its down column. The gate is never sign-flipped.
    """
    original, restored = _matrices(original), _matrices(restored)
    for role in expert.ROLES:
        if not expert._equal(original[role], restored[role]):
            raise ValueError(f"Restored {role} differs from the original FP32 bits")
    hidden, width = original["gate"].shape
    order, factors = _ordering(perm, signs, hidden)
    samples = np.random.default_rng(expert.SEED).uniform(-.25, .25, (16, width, 1)).astype("f4")
    embedded = expert.graph(original, True), None, device
    external = bound.external_expert.external_graph(restored), restored, device
    check = bound.compare([embedded, external], samples, directory)

    # compare returns hashes. Repeat the embedded reference to count changed
    # elements in each control, and verify this repeat against the first run.
    ref, labels = bound.profile(embedded, samples, directory)
    if ref.shape != samples.shape or ref.dtype != np.float32 or not np.isfinite(ref).all():
        raise ValueError("Invalid repeated DirectML reference")
    stable = (sha256(ref).hexdigest() == check["reference_sha256"]
              and check.get("first_failure", {}).get("session") != 0)
    exact = (stable and check["different"] == 0
             and check["candidate_sha256"] == check["reference_sha256"]
             and check["status"] in ("no_warm_regression", "inconclusive", "slower"))

    def control(signs):
        blob = expert.graph(_reorder(original, order, signs), True)
        output, kernels = bound.profile((blob, None, device), samples, directory)
        return output, _difference(ref, output, kernels, stable)

    plain, permutation_only = control(None)
    signed, reordered = control(factors)
    reordered["different_vs_permutation_only"] = int(np.count_nonzero(plain.view("u4") != signed.view("u4")))
    return dict(provider=bound.gpu.PROVIDER, ort=bound.ort.__version__, device=device,
                synthetic_inputs=True, batch=1, samples=len(samples), seed=expert.SEED,
                inputs_sha256=sha256(samples).hexdigest(),
                weights_sha256={k: sha256(v).hexdigest() for k, v in original.items()},
                moved=int(np.count_nonzero(order != np.arange(hidden))),
                negative_signs=int(np.count_nonzero(factors < 0)),
                reference_stable=stable, reference_repeat_kernels=labels,
                restored_exact=exact, restored=check, permutation_only=permutation_only,
                reordered=reordered, optimization_accepted=False,
                scope="One target SwiGLU. Restored RAM constants retain original order. "
                      "Both embedded controls sort gate/up rows and down columns by base index. "
                      "Only reordered also applies matching signs to up and down. "
                      "Control differences use the repeated embedded reference.")
