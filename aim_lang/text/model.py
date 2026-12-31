"""Przenośny ranking okien słów. Reguły tekstu pozostają poza uczonymi tensorami."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from aim_lang.core.contracts import save_tensors

DIM = 16
MARGIN = 32
LIMIT = 200_000
PAD = -1_000_000
RULE = "aim.text.pl.1"
PARAMS = ("context", "spelling", "prior")
STATES = ("KEEP", "SUGGEST", "REVIEW")


def digest(data):
    return sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def check_params(params):
    if set(params) != set(PARAMS):
        raise ValueError("Niezgodna lista parametrów modelu.")
    n = params["prior"].size
    if n < 2 or n > LIMIT:
        raise ValueError("Nieobsługiwany rozmiar słownika.")
    for name in PARAMS:
        x = params[name]
        shape, dtype, bound = ((n,), np.int32, 8192) if name == "prior" else ((n, DIM), np.int8, 31)
        if (x.shape != shape or x.dtype != dtype or x.max() > bound or x.min() < -bound
                or np.any(x[0] != 0)):
            raise ValueError(f"Niezgodny typ, rozmiar, zero lub zakres parametru {name}.")
    return n


def safe_graph(params, lexical_hash):
    check_params(params)
    return save_tensors(params, metadata={"aim.format": "9", "aim.kind": "text",
                        "rules": RULE, "lexicon": lexical_hash, "margin": str(MARGIN)})


def run(params, rows):
    """Proste działania całkowitoliczbowe, te same porty co ONNX."""
    n = len(params["prior"])
    if (not isinstance(rows, np.ndarray) or rows.dtype != np.int32 or rows.ndim != 2
            or rows.shape[1] != 12 or not 1 <= len(rows) <= 4096):
        raise ValueError("Wejście musi być tablicą int32[B,12] dla 1…4096 okien.")
    valid = (rows >= 0) & (rows < n)
    missing = rows[:, 4:] == -1
    bad = (~valid[:, :5].all(axis=1) | ~(valid[:, 4:] | missing).all(axis=1)
           | (missing[:, :-1] & ~missing[:, 1:]).any(axis=1))
    ids = np.where(valid, rows, 0)
    context = params["context"][ids[:, :4]].sum(axis=1, dtype=np.int32)
    forms = ids[:, 4:]
    scores = (context[:, None] * params["spelling"][forms]).sum(axis=2, dtype=np.int32)
    scores += params["prior"][forms]
    scores[missing | bad[:, None]] = PAD
    best = scores.argmax(axis=1).astype(np.int64)
    ranked = np.sort(scores, axis=1)
    review = ranked[:, -1] - ranked[:, -2] < MARGIN
    decision = np.where(review, 2, best != 0).astype(np.int64)
    return scores, best, decision, bad.astype(np.int64)


def onnx_graph(params, lexical_hash):
    import onnx
    from onnx import TensorProto as T, helper as h
    n = check_params(params)
    data = {k: params[k] for k in PARAMS}
    data.update(n=np.array(n, np.int32), zero=np.array(0, np.int32),
                pad=np.array(PAD, np.int32), minus=np.array(-1, np.int32),
                one=np.array([1], np.int64),
                two=np.array([2], np.int64), last=np.array([2], np.int64),
                threshold=np.array(MARGIN, np.float32), null=np.array(0, np.int64),
                review=np.array(2, np.int64), ctx=np.arange(4, dtype=np.int64),
                forms=np.arange(4, 12, dtype=np.int64),
                prev=np.arange(7, dtype=np.int64), nxt=np.arange(1, 8, dtype=np.int64),
                lower=np.array([0]*5 + [-1]*7, np.int32),
                i=np.array(0, np.int64), j=np.array(1, np.int64))
    nodes = []

    def op(name, inputs, output, **attrs):
        nodes.append(h.make_node(name, inputs.split(), output.split(), **attrs))

    op("Less", "input lower", "low")
    op("GreaterOrEqual", "input n", "high")
    op("Or", "low high", "invalid")
    op("Cast", "invalid", "outside", to=T.INT32)
    op("ReduceMax", "outside", "bad_range", axes=[1], keepdims=0)
    op("Gather", "input forms", "raw", axis=1)
    op("Equal", "raw minus", "padding")
    op("Gather", "padding prev", "was_empty", axis=1)
    op("Gather", "padding nxt", "next_empty", axis=1)
    op("Not", "next_empty", "filled")
    op("And", "was_empty filled", "gap")
    op("Cast", "gap", "gaps", to=T.INT32)
    op("ReduceMax", "gaps", "bad_gap", axes=[1], keepdims=0)
    op("Max", "bad_range bad_gap", "bad")
    op("Cast", "bad", "status", to=T.INT64)
    op("Cast", "bad", "failed", to=T.BOOL)
    op("Unsqueeze", "failed one", "failed_row")
    op("Or", "padding failed_row", "masked")
    op("Gather", "input ctx", "neighbors", axis=1)
    op("Where", "failed_row zero neighbors", "ctx_ids")
    op("Where", "masked zero raw", "form_ids")
    op("Gather", "context ctx_ids", "neighbors_i8", axis=0)
    op("Cast", "neighbors_i8", "vectors", to=T.FLOAT)
    op("ReduceSum", "vectors one", "summary", keepdims=1)
    op("Gather", "spelling form_ids", "candidates_i8", axis=0)
    op("Cast", "candidates_i8", "candidates", to=T.FLOAT)
    op("Mul", "summary candidates", "products")
    op("ReduceSum", "products last", "similarity", keepdims=0)
    op("Cast", "similarity", "points", to=T.INT32)
    op("Gather", "prior form_ids", "frequency", axis=0)
    op("Add", "points frequency", "score")
    op("Where", "masked pad score", "scores")
    op("Cast", "scores", "ranking", to=T.FLOAT)
    op("ArgMax", "ranking", "best", axis=1, keepdims=0, select_last_index=0)
    op("TopK", "ranking two", "leaders positions", axis=1, largest=1, sorted=1)
    op("Gather", "leaders i", "a", axis=1)
    op("Gather", "leaders j", "b", axis=1)
    op("Sub", "a b", "margin")
    op("Less", "margin threshold", "uncertain")
    op("Greater", "best null", "update")
    op("Cast", "update", "action", to=T.INT64)
    op("Where", "uncertain review action", "decision")
    value = h.make_tensor_value_info
    graph = h.make_graph(nodes, "AIM Polish context",
                         [value("input", T.INT32, ["B", 12])],
                         [value("scores", T.INT32, ["B", 8]),
                          *[value(k, T.INT64, ["B"]) for k in ("best", "decision", "status")]],
                         initializer=[onnx.numpy_helper.from_array(v, k) for k, v in data.items()])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    h.set_model_props(model, {"aim.format": "9", "aim.kind": "text",
                             "rules": RULE, "lexicon": lexical_hash})
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def artifacts(params, lexicon, assets):
    n = check_params(params)
    if n != len(lexicon["forms"]) + 1:
        raise ValueError("Niezgodne rozmiary wag i słownika.")
    vocab = encode(lexicon)
    lexical_hash = digest(vocab)
    return {"lexicon.json": vocab, "language.onnx": onnx_graph(params, lexical_hash),
            "language.safetensors": safe_graph(params, lexical_hash), **assets}


ASSETS = ("marks.onnx", "marks.safetensors", "notes.onnx", "features.json")
PINNED = dict(zip(ASSETS, (
    "1af807657ac0908fb835db183a105ee0f49b9c9b4435fc7c6fd7435432c8485b",
    "bd46a53279c060e7626b0eee80c6aec607c1c387eb3d452d56d2354134cde575",
    "10c4155f81fb8bf81f63db4f903b2e849bed5ef6c77262ec787842c9236e1cf7",
    "b4679d9864926c7efe2422bcc191d9f2a563fedb13d5ebf31b33f4af4591c5ca")))
FILES = ("lexicon.json", "language.onnx", "language.safetensors") + ASSETS


def publish(dest, files, report, *, history=None):
    folder = Path(dest)
    folder.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": RULE, "margin": MARGIN, "files": {k: digest(v) for k, v in files.items()},
                "report": report}
    if history is not None:
        manifest["history"] = history
    for name in FILES:
        (folder / name).write_bytes(files[name])
    # Manifest pojawia się dopiero po zapisie wszystkich składowych.
    (folder / "manifest.json").write_bytes(encode(manifest))
    return manifest


def open_files(folder):
    """Sprawdzenie spójności plików. Nie zastępuje znajomości źródła pakietu."""
    from safetensors import SafetensorError
    from safetensors.numpy import load

    root = Path(folder)
    manifest = json.loads((root / "manifest.json").read_bytes())
    if (not isinstance(manifest, dict) or manifest.get("schema") != RULE
            or manifest.get("margin") != MARGIN or not isinstance(manifest.get("files"), dict)
            or set(manifest["files"]) != set(FILES) or not isinstance(manifest.get("report"), dict)):
        raise ValueError("Niezgodny manifest, wersja reguł lub próg.")
    files = {}
    for name in FILES:
        path = root / name
        if not path.is_file() or path.stat().st_size > 64*1024*1024:
            raise ValueError(f"Brak lub przekroczony limit wielkości {name}.")
        files[name] = path.read_bytes()
        if (digest(files[name]) != manifest["files"][name]
                or name in PINNED and digest(files[name]) != PINNED[name]):
            raise ValueError(f"Zmieniono plik {name}.")
    try:
        params = load(files["language.safetensors"])
    except (SafetensorError, KeyError) as error:
        raise ValueError("Nie można odczytać parametrów modelu pisowni.") from error
    lexicon = json.loads(files["lexicon.json"])
    if (not isinstance(lexicon, dict) or set(lexicon) != {"forms", "pairs"}
            or not isinstance(lexicon["forms"], list) or not isinstance(lexicon["pairs"], list)):
        raise ValueError("Niezgodna struktura słownika.")
    assets = {k: files[k] for k in ASSETS}
    rebuilt = artifacts(params, lexicon, assets)
    if rebuilt != files:
        raise ValueError("Niezgodność grafu, słownika lub reguł z parametrami.")
    return params, lexicon, files, manifest


def version_folder(folder):
    root = Path(folder)
    if (root / "manifest.json").is_file() or not (root / "active.json").is_file():
        return root
    state = json.loads((root / "active.json").read_bytes())
    active = state.get("active") if isinstance(state, dict) else None
    if (not isinstance(active, str) or len(active) != 64
            or any(c not in "0123456789abcdef" for c in active)):
        raise ValueError("Niepoprawny identyfikator wybranej wersji.")
    leaf = root / "versions" / active
    if digest((leaf / "manifest.json").read_bytes()) != active:
        raise ValueError("Zmieniono wybrany model.")
    return leaf
