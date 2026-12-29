"""Replay one optimized SmolLM2 block on fixed, device-resident DirectML buffers."""

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import onnx
import onnxruntime as ort

from tools.qwen4 import probe_smol_generation as smol
from tools.qwen4 import smol_layer as layer


def _options(graph_id):
    opts = ort.RunOptions()
    opts.add_run_config_entry("gpu_graph_id", str(graph_id))
    return opts


def _device(array):
    return ort.OrtValue.ortvalue_from_numpy(array, "dml", 0)


class CapturedDirectML:
    """Same fixed position and residual-only output as optimized layer.DirectML.

    reset() replaces the KV prefix in place. Each run overwrites the same last
    position. A profiled session needs a control and at least three run calls.
    """

    def __init__(self, model, matrices, context, profile_directory=None, *, diagnostic=False, fp32=False):
        if diagnostic or fp32:
            raise ValueError("Capture requires the optimized residual-only graph")
        self.capacity = layer._capacity(context)
        self.diagnostic = self.fp32 = False
        self.profiled = profile_directory is not None
        self.calls = 0
        self._controls = []
        self._ready = False
        self._options = (_options(0), _options(-1))
        self.binding = self.cache = self.inputs = self.output = None
        reduced = onnx.ModelProto()
        reduced.CopyFrom(model)
        g = reduced.graph
        g.value_info.extend(g.output[:-3])
        del g.output[:-3]
        if len(g.output) != 3 or tuple(p.name for p in g.output[1:]) != layer._PRESENT:
            raise ValueError("Expected the residual and both layer KV outputs")
        self.names = [g.output[0].name]
        profile = Path(profile_directory) / f"capture-{uuid4().hex}" if self.profiled else None
        self.session = smol._session(reduced.SerializeToString(), 0, profile, fp32=False,
                                     fixed_kv=self.capacity, capture=True,
                                     external={n: matrices[n] for n in layer._PROJECTIONS})

    def _bind(self, k, v):
        dims = {p.name: p.shape for p in self.session.get_inputs()}
        if (dims.get("attention_mask") != [1, self.capacity]
                or any(dims.get(n) != [1, 3, self.capacity, 64] for n in layer._PAST)):
            raise ValueError("DirectML did not apply fixed layer KV dimensions")
        binding = self.session.io_binding()
        inputs = dict(inputs_embeds=_device(np.zeros((1, 1, layer.WIDTH), "f4")),
                      position_ids=_device(np.array([[self.capacity-1]], "i8")),
                      attention_mask=_device(np.ones((1, self.capacity), "i8")))
        for name, value in inputs.items():
            binding.bind_ortvalue_input(name, value)
        output = _device(np.zeros((1, 1, layer.WIDTH), "f4"))
        binding.bind_ortvalue_output(self.names[0], output)
        cache = [_device(a[None]) for a in (k, v)]
        for past, present, value in zip(layer._PAST, layer._PRESENT, cache, strict=True):
            binding.bind_ortvalue_input(past, value)
            binding.bind_ortvalue_output(present, value)
        # Retain all six owners for the entire lifetime of the captured graph.
        self.inputs, self.output, self.cache, self.binding = inputs, output, cache, binding

    def reset(self, k, v):
        self._ready = False
        if self.session is None:
            raise RuntimeError("Closed layer session")
        for a in (k, v):
            layer._check(a, (3, self.capacity, 64))
        if self.binding is None:
            self._bind(k, v)
        else:
            for entry, a in zip(self.cache, (k, v), strict=True):
                entry.update_inplace(a[None])
        self._ready = True

    def _step(self, x, control):
        if not self._ready:
            raise RuntimeError("Reset the KV buffers before running the layer")
        feed = layer._check(x, (layer.WIDTH,)).reshape(1, 1, layer.WIDTH)
        self.inputs["inputs_embeds"].update_inplace(feed)
        self.session.run_with_iobinding(self.binding, self._options[control])
        self.calls += 1
        if self.profiled:
            self._controls.append(control)
        return layer.mlp._row(self.output.numpy(), layer.WIDTH).copy()

    def control(self, x):
        return self._step(x, True)

    def run(self, x):
        return self._step(x, False)

    def finish(self):
        if self.session is None:
            return None
        self._ready = False
        try:
            if not self.profiled:
                return None
            trace = Path(self.session.end_profiling())
        finally:
            self.session = None
            self.binding = self.cache = self.inputs = self.output = None
        from tools.qwen4.probe_smol_reference import audit_profile, replay_observed
        placement = audit_profile(json.loads(trace.read_text("utf8")), self._controls)
        if not replay_observed(placement):
            raise ValueError("Missing controlled DirectML recording or repeated replays")
        placement.update(capture_verified=True, fixed_kv=self.capacity)
        return placement
