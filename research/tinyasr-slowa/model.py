"""TinyASR z ujawnionymi wynikami pośrednimi oraz pętla pisania tekstu policzona poza plikiem ONNX.

Wszystko liczy ONNX Runtime na jednym wątku i bez optymalizacji grafu, żeby ostatnie bity się nie zmieniały.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

MODEL_SHA = "e79dac9ce1c62a4ed5262f4a75d07a78a543000145cbe70855772144c652b85b"
TOKENS_SHA = "03e0688d1ce0e318bab2f289d20c9e9702ba7d2fb1157242c9d03bc4ac0d341d"
RATE = 16000
STACKS = (2, 2, 3, 3, 3, 2)
STEP = (1, 2, 4, 8, 4, 2)          # ile ramek wejściowych (20 ms) obejmuje jedna ramka stosu
NAMES = ["dźwięk", "sploty", *(f"w{i + 1}" for i in range(15)), "wyjście"]
STACK_OF = [s for s, n in enumerate(STACKS) for _ in range(n)]
ort.set_default_logger_severity(3)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def options(level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL):
    o = ort.SessionOptions()
    o.graph_optimization_level = level
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    return o


def session(model, level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL):
    data = model if isinstance(model, (str, bytes)) else model.SerializeToString()
    return ort.InferenceSession(data, options(level), providers=["CPUExecutionProvider"])


def centres(kind, n):
    """Środek każdej ramki w próbkach. `kind` to numer opisu z NAMES."""
    k = np.arange(n)
    if kind == 0:                       # okno 400 próbek co 160, brzeg odbity o 120
        return k * 160 + 80
    step = {1: 1, 17: 2}.get(kind) or STEP[STACK_OF[kind - 2]]
    return 320 * (step * k + (step - 1) / 2) + 720   # sploty 3x3 przesuwają środek o 4 okna


def layer_outputs(graph):
    """Wynik każdej z 15 warstw: dodawanie tuż po końcowym obejściu warstwy."""
    users = {}
    for n in graph.node:
        for k in n.input:
            users.setdefault(k, []).append(n)
    result = []
    for n in graph.node:
        if n.op_type == "Mul" and any(k.endswith("_bypass_bypass_scale") for k in n.input):
            add, = users[n.output[0]]
            assert add.op_type == "Add"
            result.append(add.output[0])
    assert len(result) == 15
    return result


def shuffled(model, seed):
    """Ta sama sieć z wartościami przestawionymi losowo wewnątrz każdej tabeli wyuczonych wag kodera."""
    rng = np.random.default_rng(seed)
    other = onnx.ModelProto()
    other.CopyFrom(model)
    count = 0
    loop = next(i for i, n in enumerate(other.graph.node) if n.op_type == "Loop")
    used = {k for n in other.graph.node[:loop] for k in n.input}
    for t in other.graph.initializer:
        learned = t.name.startswith(("encoder_", "onnx::MatMul", "/Transpose_")) or "chunkwise" in t.name
        if t.data_type != onnx.TensorProto.FLOAT or t.name not in used or not learned:
            continue
        a = numpy_helper.to_array(t)
        if a.size > 2:
            t.CopyFrom(numpy_helper.from_array(rng.permutation(a.ravel()).reshape(a.shape), t.name))
            count += a.size
    return other, count


class Asr:
    def __init__(self, folder, language=0, seed=None):
        folder = Path(folder)
        path, tokens = folder / "model/model.onnx", folder / "tok/tokenizer.json"
        assert sha(path) == MODEL_SHA and sha(tokens) == TOKENS_SHA, "Inny plik modelu lub słownika."
        model = onnx.load(path)
        if seed is not None:
            model, self.shuffled_values = shuffled(model, seed)
        graph = model.graph
        self.language = np.array([language], np.int64)
        vocab = json.loads(tokens.read_text(encoding="utf-8"))["model"]["vocab"]
        self.pieces = {i: p for p, i in vocab.items()} if isinstance(vocab, dict) else dict(enumerate(vocab))
        loop = next(i for i, n in enumerate(graph.node) if n.op_type == "Loop")
        body = graph.node[loop].attribute[0].g
        frames = body.node[0].input[0]
        gemm = next(n for n in graph.node if n.output[0] == next(m for m in graph.node if m.output[0] == frames).input[0])
        self.names = ["/Log_output_0", "/Add_13_output_0", *layer_outputs(graph), gemm.input[0], frames]
        self.original = None
        w = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
        shown = onnx.ModelProto()
        shown.CopyFrom(model)
        del shown.graph.node[loop:]
        keep = {k for n in shown.graph.node for k in n.input}
        inits = [t for t in shown.graph.initializer if t.name in keep]
        del shown.graph.initializer[:]
        shown.graph.initializer.extend(inits)
        del shown.graph.output[:]
        shown.graph.output.extend(helper.make_empty_tensor_value_info(k) for k in self.names)
        self.encoder = session(shown)
        self._path = str(path)
        # Wagi dekodera i łącznika, nazwy odczytane z ciała pętli.
        ids, offsets = w["onnx::Slice_8178"], w["onnx::Gather_8179"]
        self.allowed = ids[offsets[language]:offsets[language + 1]]
        self.row = {int(t): i for i, t in enumerate(self.allowed)}
        self.w = dict(emb=w["decoder_embedding_weight"], conv=w["decoder_conv_weight"],
                      out=w["joiner_output_linear_weight"][self.allowed], out_b=w["joiner_output_linear_bias"][self.allowed],
                      dur=w["joiner_duration_linear_weight"], dur_b=w["joiner_duration_linear_bias"],
                      dec=w["joiner_decoder_proj_weight"], dec_b=w["joiner_decoder_proj_bias"])
        gate = next(n for n in self._walk(body) if n.op_type == "Gemm" and n.output[0] == "gates")
        proj = next(n for n in self._walk(body) if n.op_type == "Gemm" and n.input[0] == "h")
        self.w.update(lstm=w[gate.input[1]], lstm_b=w[gate.input[2]], proj=w[proj.input[1]])
        self.start_prev = w["onnx::Loop_9458"]

    def _walk(self, graph):
        for n in graph.node:
            yield n
            for a in n.attribute:
                if a.type == a.GRAPH:
                    yield from self._walk(a.g)

    def encode(self, audio):
        """Lista 18 opisów jak w NAMES (ramki × liczby) oraz ramki dla łącznika."""
        x = np.asarray(audio, np.float32)[None]
        out = self.encoder.run(None, {"input_values": x, "language": self.language})
        out = [o.reshape(o.shape[0] if o.ndim < 3 or o.shape[1] == 1 else o.shape[1], -1) for o in out]
        return out[:-1], out[-1]

    def run_original(self, audio, default=False):
        """Numery z niezmienionego pliku ONNX."""
        if self.original is None:
            self.original = {}
        if default not in self.original:
            level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL if default else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            self.original[default] = session(self._path, level)
        return self.original[default].run(None, {"input_values": np.asarray(audio, np.float32)[None], "language": self.language})[0]

    # ------------------------------------------------ pamięć tekstu i łącznik

    def memory(self, state, token):
        """Nowa pamięć po kawałku `token`. Stan: (h, c, poprzedni wektor)."""
        w = self.w
        h, c, prev = state
        cur = w["emb"][token][None]
        # Splot z 128 grupami: każda grupa liczy 4 wyjścia z 4 wejść i 2 ostatnich kawałków.
        pair = np.stack([prev[0], cur[0]], 1).reshape(128, 4, 2)
        z = np.einsum("gkt,gokt->go", pair, w["conv"].reshape(128, 4, 4, 2)).reshape(1, 512)
        gates = np.concatenate([cur, h], 1) @ w["lstm"].T + w["lstm_b"]
        sig = lambda v: 1 / (1 + np.exp(-v))
        i, f, g, o = np.split(gates, 4, 1)
        c = sig(f) * c + sig(i) * np.tanh(g)
        h = sig(o) * np.tanh(c)
        y = (h @ w["proj"] + np.maximum(z, 0)) @ w["dec"].T + w["dec_b"]
        return (h, c, cur), y[0]

    def start(self):
        zero = np.zeros((1, 512), np.float32)
        return self.memory((zero, zero, self.start_prev.reshape(1, 512)), 0)

    def joint(self, frames, y):
        """Oceny kawałków i skoków przed softmax. Działa dla jednej lub wielu ramek."""
        j = np.tanh(frames + y)
        return j @ self.w["out"].T + self.w["out_b"], j @ self.w["dur"].T + self.w["dur_b"]

    def decode(self, frames):
        """Ta sama pętla co w pliku. Zwraca numery kroków i ślad: (ramka, kawałek, pamięć przed)."""
        t, run, steps, trace = 0, 0, [], []
        state, y = self.start()
        while t < len(frames):
            out, dur = self.joint(frames[t], y)
            token = int(self.allowed[int(out.argmax())])
            steps.append(token)
            trace.append((t, token, state, y))
            jump = 1 + int(dur[1:].argmax()) if token == 0 else int(dur.argmax())
            run = run + 1 if jump == 0 else 0
            if run >= 5:
                jump, run = 1, 0
            if token:
                state, y = self.memory(state, token)
            t += jump
        return steps, trace

    def text(self, steps):
        return "".join(self.pieces[int(i)] for i in steps if int(i) >= 3).replace("▁", " ").strip()


def log_softmax(x):
    x = np.asarray(x, np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def logsum(values):
    values = [v for v in values if v > -math.inf]
    if not values:
        return -math.inf
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))
