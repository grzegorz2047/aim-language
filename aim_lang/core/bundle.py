"""Portable inference pairs. Inspect verifies data without starting an inference session."""
from hashlib import sha256
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

NAMES = ("model.safetensors", "model.onnx")
SCHEMA = "aim.bundle/1"


def ports(raw):
    import onnx
    from .replacement import _require_inline_tensors
    try:
        model = onnx.load_model_from_string(raw)
        _require_inline_tensors(model)
        onnx.checker.check_model(model)
    except Exception as exc:
        raise ValueError(f"Niepoprawny graf ONNX: {exc}") from exc

    def describe(v):
        tensor = v.type.tensor_type
        dtype = onnx.TensorProto.DataType.Name(tensor.elem_type).lower()
        shape = [d.dim_param or d.dim_value for d in tensor.shape.dim]
        return dict(name=v.name, dtype=dtype, shape=shape)
    return {key: [describe(item) for item in values]
            for key, values in (("inputs", model.graph.input), ("outputs", model.graph.output))}


def inspect_bundle(root):
    root = Path(root)
    manifest = root / "manifest.json"
    if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 1024**2:
        raise ValueError("Brak lokalnego manifestu lub przekroczono 1 MiB.")
    m = json.loads(manifest.read_bytes())
    if not isinstance(m, dict) or m.get("schema") != SCHEMA or not isinstance(m.get("files"), dict):
        raise ValueError("Nieobsługiwana wersja pakietu.")
    if not isinstance(m.get("source_sha256"), str) or not re.fullmatch("[0-9a-f]{64}", m["source_sha256"]):
        raise ValueError("Brak skrótu źródła lub nieprawidłowy format.")
    if set(m["files"]) != set(NAMES):
        raise ValueError("Pakiet wymaga dwóch modeli.")
    for name in NAMES:
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Brak pliku {name} lub dowiązanie.")
        raw = path.read_bytes()
        if m["files"][name] != dict(bytes=len(raw), sha256=sha256(raw).hexdigest()):
            raise ValueError(f"Niezgodny rozmiar lub skrót {name}.")
        if name.endswith(".onnx"):
            actual = ports(raw)
            if json.dumps(m.get("ports"), sort_keys=True) != json.dumps(actual, sort_keys=True):
                raise ValueError("Niezgodny typ, nazwa lub kształt portów.")
        else:
            from safetensors import safe_open, SafetensorError
            try:
                with safe_open(str(path), framework="np") as handle:
                    kind = (handle.metadata() or {}).get("aim.kind", "program")
            except SafetensorError as exc:
                raise ValueError("Błędny nagłówek wag.") from exc
            if kind != m.get("kind"):
                raise ValueError("Zmieniono rodzaj programu.")
    return m


def create(source, dest):
    from aim_lang.records.extensions import source_kind, compile_pair
    from aim_lang.records.source import tokens
    from aim_lang.frames.program import metadata, frame_source
    source, dest = Path(source), Path(dest)
    if dest.exists() or dest.is_symlink() or source.suffix.lower() != ".aim":
        raise ValueError("Podaj źródło .aim i nowy katalog docelowy.")
    text = source.read_text("utf-8-sig")
    if source_kind(text):
        pair = compile_pair(text, source.parent)
    elif next(tokens(text), ("",))[0] == "plan":
        from aim_lang.records.pipeline import compile_step
        pair = compile_step(source, ())
    elif frame_source(source):
        from aim_lang.frames.compiler import compile_frames
        pair = compile_frames(text, source.parent)
    else:
        from .compiler import compile_source
        from .sparse import output_pair
        pair = output_pair(compile_source(text, base_dir=source.parent), None)
    kind = metadata(pair[0], ".safetensors").get("aim.kind", "program")
    m = dict(schema=SCHEMA, kind=kind, source_sha256=sha256(text.encode()).hexdigest(),
             ports=ports(pair[1]), files={})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        for name, data in zip(NAMES, pair, strict=True):
            (stage / name).write_bytes(data)
            m["files"][name] = dict(bytes=len(data), sha256=sha256(data).hexdigest())
        (stage / "manifest.json").write_text(json.dumps(m, sort_keys=True, indent=2)+"\n",
                                              encoding="utf8", newline="\n")
        inspect_bundle(stage)
        if dest.exists() or dest.is_symlink():
            raise ValueError("Katalog docelowy już istnieje.")
        stage.rename(dest)
    return m
