"""Drugi wariant build: wyniki od razu trafiają na dysk, a kontrole czytają gotowe pliki.

To doświadczenie, a nie część AIM. pomiar.py podstawia tę funkcję zamiast cli._build.
Pliki powstają w ukrytym katalogu obok programu i dostają docelowe nazwy dopiero
po wszystkich kontrolach. os.link odmawia, gdy docelowa nazwa jest zajęta.
"""

from hashlib import sha256
import os
from pathlib import Path
import tempfile

import numpy as np
import onnxruntime as ort
from safetensors.numpy import load_file, save_file

from aim_lang.net import cli
from aim_lang.net.build import build_net
from aim_lang.net.limits import DEFAULT
from aim_lang.net.syntax import format_net
from aim_lang.net.wire import _MODEL, _plan


def _pieces(model):
    for part in _plan(model, _MODEL)[1]:
        yield part if isinstance(part, bytes) else part.raw_data


def _session(path):
    # Te same opcje co w verify.make_session.
    options = ort.SessionOptions()
    options.log_severity_level = 4
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ValueError(f"Nie można uruchomić grafu w ONNX Runtime: {exc}") from exc


def build(path, snapshot=None, limits=DEFAULT):
    net, files, _ = cli._source(path, snapshot, limits)
    targets = [path.with_suffix(".onnx"), path.with_suffix(".safetensors")]
    for target in targets:
        if target.exists() or target.is_symlink():
            raise ValueError(f"Plik już istnieje: {target}. Wybierz inną nazwę lub katalog.")
    model = build_net(net, files, limits)
    with tempfile.TemporaryDirectory(prefix=".aim-", dir=path.parent) as folder:
        onnx_path, bundle_path = Path(folder) / "model.onnx", Path(folder) / "program.safetensors"
        payload = {"aim.source": format_net(net).encode(), **files}
        save_file({name: np.frombuffer(data, np.uint8) for name, data in payload.items()}, bundle_path)
        del payload, files
        checksum = sha256()
        with onnx_path.open("xb") as stream:
            for part in _pieces(model):
                stream.write(part)
                checksum.update(part)
        del model, part
        # Odtworzony model porównujemy z bajtami pliku, a nie z pamięcią.
        if bundle_path.stat().st_size > 2 * limits.bytes:
            raise ValueError("Nie udało się odtworzyć identycznego planu z SafeTensors.")
        again, stored = sha256(), sha256()
        with onnx_path.open("rb") as stream:
            for part in _pieces(cli._rebuild(load_file(bundle_path), limits)):
                again.update(part)
                stored.update(stream.read(len(part)))
            rest = stream.read(1)
        del part
        if rest or not again.digest() == stored.digest() == checksum.digest():
            raise ValueError("Nie udało się odtworzyć identycznego planu z SafeTensors.")
        _session(onnx_path)
        made = []
        try:
            for temporary, target in zip((onnx_path, bundle_path), targets, strict=True):
                os.link(temporary, target)
                made.append(target)
        except BaseException:
            for target in made:
                target.unlink()
            raise
    for target in targets:
        print(f"{cli._terminal(target)}  ({target.stat().st_size} B)")
