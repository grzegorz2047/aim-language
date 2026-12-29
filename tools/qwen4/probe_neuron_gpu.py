"""Independent odd-coordinate check for a neuron pair chosen on even coordinates."""

from hashlib import sha256

import numpy as np

from tools.qwen4 import probe_bound_expert as bound, probe_expert_gpu as expert


WIDTH, SAMPLES = 1024, 256


def _neuron(weights, index):
    gate, up, down = (weights[name] for name in expert.ROLES)
    if (any(not isinstance(a, np.ndarray) or a.dtype != np.float32 or a.ndim != 2
            for a in (gate, up, down)) or gate.shape != up.shape or down.shape != gate.shape[::-1]
            or gate.shape[1] != 2 * WIDTH):
        raise ValueError("Expected FP32 SwiGLU projections with input and output width 2048")
    if (isinstance(index, bool) or not isinstance(index, (int, np.integer))
            or not 0 <= index < gate.shape[0]):
        raise ValueError("Invalid neuron index")
    i = int(index)
    # Slice before inspecting values. No even coordinate enters the test graph.
    selected = dict(gate=np.ascontiguousarray(gate[i:i+1, 1::2]),
                    up=np.ascontiguousarray(up[i:i+1, 1::2]),
                    down=np.ascontiguousarray(down[1::2, i:i+1]))
    if any(not np.isfinite(a).all() for a in selected.values()):
        raise ValueError("Non-finite neuron weights")
    return selected


def _metrics(target, output):
    # All samples and all output coordinates form one vector. No fitted scale.
    a, b = target.ravel().astype("f8"), output.ravel().astype("f8")
    norm_a, norm_b = np.sqrt(np.sum(a * a)), np.sqrt(np.sum(b * b))
    cosine = np.sum(a * b) / (norm_a * norm_b) if norm_a and norm_b else None
    xor = target.view("u4") ^ output.view("u4")
    return dict(cosine=float(np.clip(cosine, -1, 1)) if cosine is not None else None,
                relative_l2=float(np.sqrt(np.sum((a - b) ** 2)) / norm_a) if norm_a else None,
                compared=target.size, different=int(np.count_nonzero(xor)),
                different_bits=int.from_bytes(xor.tobytes(), "little").bit_count())


def neuron_control(base, target, top, device, directory):
    """Compare the full odd-coordinate contribution of three single-neuron graphs.

    The caller selects top on even coordinates. The control is the next base
    neuron with wraparound. Zero norms make cosine or relative L2 undefined
    and are reported as null. No sign changes, normalization or rescaling.
    """
    goal = _neuron(target, top["target"])
    matched = _neuron(base, top["base"])
    hidden = base["gate"].shape[0]
    if hidden < 2:
        raise ValueError("Expected a distinct control neuron")
    neighbor = (int(top["base"]) + 1) % hidden
    control = _neuron(base, neighbor)

    rng = np.random.default_rng(expert.SEED)
    samples = rng.uniform(-.25, .25, (SAMPLES, WIDTH)).astype("f4").T.copy()[None]
    report = dict(ort=bound.ort.__version__, provider=bound.gpu.PROVIDER, device=int(device),
                  synthetic_inputs=True, seed=expert.SEED, width=WIDTH, samples=SAMPLES,
                  inputs_sha256=sha256(samples).hexdigest(), optimization_accepted=False,
                  scope="Single-neuron SwiGLU contributions on odd input and output coordinates "
                        "(zero-based). Direct replacement without rescaling. Control is the next "
                        "base neuron modulo hidden width. Metrics pool all 256 vectors.")
    for key, index, weights in (("target", top["target"], goal), ("matched", top["base"], matched),
                                ("control", neighbor, control)):
        graph = bound.columns(expert.graph(weights, True), SAMPLES)
        out, kernels = bound.profile((graph, None, device), samples, directory)
        if out.shape != samples.shape or out.dtype != np.float32 or not np.isfinite(out).all():
            raise ValueError(f"Invalid DirectML output for {key}")
        row = dict(index=int(index), sha256=sha256(out).hexdigest(), kernels=kernels)
        if key == "target":
            reference = out
        else:
            row.update(_metrics(reference, out))
        report[key] = row
    return report
