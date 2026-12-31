"""Zbierz trasy Qwen4 dla kolejnych pojedynczych tokenów, bez trybu native.

Czytnik (shard, offset, count) działa współbieżnie. Musi dostarczyć sprawdzone
bajty lub zgłosić wyjątek. Wywołujący zapewnia kompletność i integralność wag
wspólnych przed załadowaniem GGUF. Sprawdzamy przypięte nagłówki obu części.
Hook zabezpiecza operandy obliczeń, nie wyłącza prefetch mapowania przez system.
"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter, perf_counter_ns

import numpy as np

from tools.qwen4.moe import ExpertStream, projection
from tools.qwen4.verify import MODEL, verify_files


# Qwen4Exp, llama.cpp fd36a77cf. Tylko jedna sekwencja tokenów tekstowych.
_PLE = "per_layer_token_embd.weight"
_ROWS, _ROW_BYTES = 160003584, 72
_EOS = 248044
_VOCAB = 248320
_MULT = (23703573157769, 20109073645365, 8052911324071)
_VOCABS = (10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
           10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339)
_NAMES = tuple(f"blk.{layer}.ffn_{role}_exps.weight"
               for layer in range(40) for role in ("gate", "up", "down"))
# GET_ROWS dla lokalnych aktywacji i pamięci sekwencji w tym konkretnym grafie.
_LOCAL = re.compile(r"cache_(?:r|s|ple_r)_l\d+ \(reshaped\)|cache_idx_k_l\d+ \(view\)|"
                    r"ffn_moe_probs-\d+ \(reshaped\)|attn_output-\d+|l_last-\d+ \(reshaped\)|hc_inject-\d+")


def _ple_indices(history):
    token = history[-1]
    prev = history[-2] if len(history) >= 2 else _EOS
    prev2 = history[-3] if len(history) >= 3 and prev != _EOS else _EOS
    pair = token * _MULT[0] ^ prev * _MULT[1]
    triple = pair ^ prev2 * _MULT[2]
    result = []
    offset = 0
    for i, size in enumerate(_VOCABS):
        result.append(offset + ((pair if i < 8 else triple) & ((1 << 64) - 1)) % size)
        offset += size
    return result


def _cpu(*args, **kwargs):
    # Testy i narzędzia analizujące raporty nie potrzebują lokalnej DLL.
    from tools.qwen4.engine import CPU
    return CPU(*args, **kwargs)


class _Capture:
    def __init__(self, tensors, reader):
        self.tensors = tensors
        self.reader = reader
        self.allowed = frozenset()
        self.ple_digests = {}
        self.route = []
        self.rows = {}

    def read_projection(self, offset, size):
        if (offset, size) not in self.allowed:
            raise ValueError("Odczyt spoza bieżącej trójki ekspertów.")
        return self.reader(0, offset, size)

    def prepare(self, history, pool):
        self.route = []
        self.load_ns = 0
        self.token = history[-1]
        self.indices = _ple_indices(history)
        self.ple_seen = False
        self.allowed = frozenset()
        # PLE jest wyznaczane z historii przed wywołaniem llama_process.
        def read_row(i):
            return self.reader(1, 192 + i * _ROW_BYTES, _ROW_BYTES)

        self.rows = {}
        for i, data in zip(self.indices, pool.map(read_row, self.indices), strict=True):
            if not isinstance(data, bytes) or len(data) != _ROW_BYTES:
                raise ValueError(f"Niepełny wiersz PLE {i}.")
            digest = sha256(data).hexdigest()
            if self.ple_digests.setdefault(i, digest) != digest:
                raise ValueError(f"Zmieniono wiersz PLE {i}.")
            self.rows[i] = data

    def hook(self, event):
        name, ids = event["source"], event["indices"]
        if event["op"] == "GET_ROWS":
            if name == _PLE:
                if (self.ple_seen or ids != self.indices or event["stride"] != _ROW_BYTES
                        or event["type_id"] != 20 or event["size"] != _ROWS * _ROW_BYTES
                        or event["ne"] != [128, _ROWS, 1, 1] or event["index_shape"] != [16, 1, 1, 1]):
                    raise ValueError("Niezgodny układ lub indeksy PLE.")
                self.ple_seen = True
                return self.rows
            if name == "token_embd.weight":
                if (ids not in ([self.token], [0]) or event["type_id"] != 8
                        or event["stride"] != 2176 or event["size"] != _VOCAB * 2176
                        or event["ne"] != [2048, _VOCAB, 1, 1]):
                    raise ValueError("Niezgodny układ osadzeń tokenów.")
                return None  # Pełny tensor wspólny, zweryfikowany przez dostawcę.
            if name in self.tensors or not _LOCAL.fullmatch(name):
                raise ValueError(f"Nieznane źródło GET_ROWS {name!r}.")
            return None

        pos = len(self.route)
        if (event["op"] != "MUL_MAT_ID" or pos >= len(_NAMES)
                or name != _NAMES[pos] or not self.ple_seen):
            raise ValueError(f"Niezgodna kolejność projekcji lub brak PLE przy {name!r}.")
        t = self.tensors[name]
        stride = event["stride"]
        if (len(ids) != 8 or len(set(ids)) != 8
                or any(type(i) is not int or not 0 <= i < 256 for i in ids)
                or t.typ != event["type_id"] or t.size != event["size"]
                or event["ne"] != [*t.shape, 1] or stride != projection(t, 0)[1]
                or event["index_shape"] != [8, 1, 1, 1]):
            raise ValueError(f"Niezgodny układ lub indeksy ekspertów {name}.")
        if pos % 3 == 0:
            self.allowed = frozenset(projection(self.tensors[k], i)
                                     for k in _NAMES[pos:pos + 3] for i in ids)
        elif ids != self.route[-1][1]:
            raise ValueError("Różne indeksy ekspertów wewnątrz trójki.")
        # Pierwsze load planuje całą trójkę. Kolejne czekają tylko na brakujące
        # wyniki, więc czas pracy w tle podczas obliczeń GGML nie powiększa sumy.
        started = perf_counter_ns()
        data = self.stream.load(name, ids, stride)
        self.load_ns += perf_counter_ns() - started
        if pos % 3 == 2:
            self.allowed = frozenset()
        if data.keys() != set(ids) or any(len(row) != stride for row in data.values()):
            raise ValueError("Niepełna projekcja eksperta.")
        self.route.append([name, list(ids), stride])
        return data


def collect(directory, prompt, steps, reader, *, memory_bytes=0, policy="layers", threads=4, workers=12,
            expected_logits=()):
    """Zwróć dane do JSON. SHA-256 obejmuje wszystkie logity FP32 każdego kroku.

    load_seconds mierzy czas obserwatora wewnątrz stream.load, w tym oczekiwanie
    na odczyt i sprawdzenie SHA. To część infer_seconds. Przygotowanie wierszy
    PLE mierzymy osobno. load_calls i load_seconds dotyczą danego kroku, a na
    najwyższym poziomie obejmują cały przebieg.
    """
    if (type(steps) is not int or not 1 <= steps <= 128 or not isinstance(prompt, str)
            or not prompt or not callable(reader)):
        raise ValueError("Wymagany jeden token, 1–128 kroków i czytnik zakresów.")
    start = perf_counter()
    paths = [Path(directory) / MODEL.format(i) for i in (1, 2)]
    tensors = verify_files(paths, sample=True)
    for name in _NAMES:
        t = tensors.get(name)
        shape = (512, 2048, 256) if "_down_" in name else (2048, 512, 256)
        if t is None or t.name != name or tuple(t.shape) != shape:
            raise ValueError(f"Nieznany tensor ekspertów {name}.")
        projection(t, 255)
    capture = _Capture(tensors, reader)
    report = dict(prompt=prompt, mode="direct", routes=[], steps=[], tokens=[],
                  threads=threads, workers=workers, native_verified=False)
    history = []
    with (ExpertStream(tensors, mode="direct", read_range=capture.read_projection,
                       memory_bytes=memory_bytes, memory_policy=policy,
                       workers=workers, call_limit=0) as stream,
          ThreadPoolExecutor(max_workers=min(workers, 16)) as pool,
          _cpu(paths[0], n_ctx=128, threads=threads, hook=capture.hook, enable=True) as cpu):
        capture.stream = stream
        ids = cpu.tokens(prompt).tolist()
        if len(ids) != 1 or cpu.v != _VOCAB or not 0 <= ids[0] < _VOCAB:
            raise ValueError("Wymagany dokładnie jeden token wejściowy Qwen4.")
        report["setup_seconds"] = perf_counter() - start
        for step in range(steps):
            history.extend(ids)
            before = perf_counter()
            capture.prepare(history, pool)
            prepared = perf_counter()
            scores, _ = cpu.infer(ids, reset=step == 0)
            end = perf_counter()
            stats = stream.stats()
            if (not capture.ple_seen or len(capture.route) != len(_NAMES) or stream.pending
                    or stats["calls"] != (step + 1) * len(_NAMES)):
                raise ValueError("Niepełna trasa ekspertów lub PLE.")
            if (scores.shape != (_VOCAB,) or scores.dtype != np.float32
                    or not np.isfinite(scores).all() or scores.min() == scores.max()):
                raise ValueError("Nieprawidłowe logity Qwen4.")
            fingerprint = sha256(scores.tobytes()).hexdigest()
            if step < len(expected_logits) and fingerprint != expected_logits[step]:
                raise ValueError(f"Niezgodny skrót logitów w kroku {step + 1}.")
            token = int(scores.argmax())
            report["routes"].append(capture.route)
            report["tokens"].append(token)
            report["steps"].append(dict(
                input=ids, token=token, text=cpu.piece(token), sha256=fingerprint,
                top5=[[int(i), float(scores[i])] for i in np.argsort(-scores, kind="stable")[:5]],
                ple_indices=capture.indices, ple_seconds=prepared - before, infer_seconds=end - prepared,
                load_calls=len(capture.route), load_seconds=capture.load_ns / 1_000_000_000,
                stream=stats))
            ids = [token]
        report["stream"] = stream.stats()
        report["load_calls"] = report["stream"]["calls"]
        report["load_seconds"] = sum(item["load_seconds"] for item in report["steps"])
        report["digests"] = [[k, i, h] for (k, i), h in sorted(stream.digests.items())]
        report["ple_digests"] = sorted([i, h] for i, h in capture.ple_digests.items())
    report["seconds"] = perf_counter() - start
    return report
