"""Wymień warstwy jednego nazwanego klasyfikatora bez źródła programu AIM."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .contracts import policy_for, save_tensors
from .evaluation import embedded
from .models import load_artifact, load_classifier


def _copy_parameters(artifact, name, candidate):
    policy = policy_for(artifact, name)
    if policy == "immutable":
        raise ValueError(f"Model {name!r} jest immutable. Nie można wymienić jego wag.")
    _, current, expected = embedded(artifact, name)
    fresh, actual = load_classifier(candidate)
    if actual is None:
        raise ValueError("Nowy klasyfikator wymaga opisu. Dodaj classes w train i nazwy cech w CSV.")
    if actual.features != expected.features:
        raise ValueError("Niezgodne nazwy lub kolejność cech. Sprawdź nagłówki CSV.")
    if actual.classes != expected.classes:
        raise ValueError("Niezgodne nazwy lub kolejność klas. Sprawdź listę classes.")
    if [w.shape for w, _ in fresh] != [w.shape for w, _ in current.layers]:
        raise ValueError("Niezgodna architektura. Liczba i rozmiary warstw muszą pozostać bez zmian.")
    # Oba zestawy przeszły przez read_layers, które wymaga float32 i zgodnych przesunięć.
    params = {}
    for i, (weight, bias) in enumerate(fresh):
        if policy == "adaptive" and i < len(fresh) - 1:
            if any(a.tobytes() != b.tobytes()
                   for a, b in zip((weight, bias), current.layers[i], strict=True)):
                raise ValueError("Model adaptive pozwala zmieniać tylko ostatnią warstwę.")
            continue
        prefix = f"{current.prefix}layers.{i}."
        params[prefix + "weight"] = weight
        params[prefix + "bias"] = bias
    return params


def _reject_kind(meta):
    """Nazwij rodzaj programu, którego sieci nie wymienia się przez replace i audit."""
    kind = (meta or {}).get("aim.kind")
    if kind == "recognize":
        raise ValueError("To czytnik recognize. Użyj aim reader update lub aim reader audit.")
    if kind in ("record", "decide", "generate", "raster", "pipeline"):
        raise ValueError(f"Program {kind} ma stałe wagi. Zmień model źródłowy i zbuduj program ponownie.")


def load_safe_program(path):
    from safetensors import SafetensorError, safe_open

    from .runtime import prepare_cell, steps_per_token

    try:
        with safe_open(str(path), framework="numpy") as file:
            metadata = file.metadata()
            tensors = {k: file.get_tensor(k) for k in file.keys()}
    except (SafetensorError, TypeError, KeyError) as error:
        raise ValueError("Nie można odczytać programu SafeTensors.") from error
    if (metadata or {}).get("aim.kind") == "frames":
        from aim_lang.frames.compiler import validate_frames
        from aim_lang.frames.program import frame_spec
        if validate_frames(tensors) != frame_spec(metadata):
            raise ValueError("Niepoprawny opis ramek.")
        return tensors, metadata
    _reject_kind(metadata)
    if "h0" not in tensors or "b" not in tensors:
        raise ValueError("Podaj gotowy program AIM jako pierwszy argument.")
    prepare_cell(tensors)
    steps_per_token(tensors)
    return tensors, metadata


def _safetensors(path, name, candidate):
    tensors, metadata = load_safe_program(path)
    tensors.update(_copy_parameters(tensors, name, candidate))
    return save_tensors(tensors, metadata)


def _require_inline_tensors(model):
    """Przejrzyj również tensory w podgrafach przed przekazaniem pliku do sprawdzenia."""
    from google.protobuf.message import Message
    from onnx import TensorProto

    stack = [model]
    while stack:
        item = stack.pop()
        if isinstance(item, TensorProto):
            if item.external_data or item.data_location != TensorProto.DEFAULT:
                raise ValueError("Program ONNX musi zawierać wszystkie dane wewnątrz pliku.")
            continue
        for field, value in item.ListFields():
            if field.type == field.TYPE_MESSAGE:
                if isinstance(value, Message):
                    stack.append(value)
                else:
                    stack.extend(value)


def load_onnx_program(path):
    model = load_artifact(path)
    _require_inline_tensors(model)
    meta = {item.key: item.value for item in model.metadata_props}
    if meta.get("aim.kind") == "frames":
        from aim_lang.frames.program import frame_spec
        frame_spec(meta)
        return model
    _reject_kind(meta)
    if not any(node.op_type == "Loop" for node in model.graph.node):
        raise ValueError("Podaj gotowy program AIM jako pierwszy argument.")
    return model


def check_graph(model):
    import onnx

    try:
        onnx.checker.check_model(model, full_check=True)
    except (onnx.checker.ValidationError, onnx.shape_inference.InferenceError,
            ValueError, RuntimeError) as error:
        raise ValueError("Niepoprawny graf programu ONNX.") from error


def _onnx(path, name, candidate):
    import onnx

    model = load_onnx_program(path)
    check_graph(model)
    changes = _copy_parameters(model, name, candidate)
    for tensor in model.graph.initializer:
        if tensor.name in changes:
            # Keep tensor descriptions and user metadata intact. Shape and
            # float32 type were matched by _copy_parameters before mutation.
            fresh = changes[tensor.name]
            if tensor.HasField("raw_data"):
                tensor.raw_data = onnx.numpy_helper.from_array(fresh).raw_data
            else:
                tensor.float_data[:] = fresh.reshape(-1).tolist()
    check_graph(model)
    return model.SerializeToString()


def _publish(staged, dest):
    # W Windows rename odmawia nadpisania istniejącego pliku, inaczej niż w POSIX.
    if os.name == "nt":
        staged.rename(dest)
    else:
        dest.hardlink_to(staged)


def replace(program, name, candidate, *, output=None):
    """Zapisz nowy plik tego samego formatu. Nie nadpisuj istniejących ścieżek."""
    program = Path(program)
    dest = Path(output) if output is not None else program.with_suffix(".updated" + program.suffix)
    if dest.suffix.lower() != program.suffix.lower():
        raise ValueError("Rozszerzenie kopii musi być takie samo jak rozszerzenie programu.")
    if dest.exists() or dest.is_symlink():
        raise ValueError(f"Plik {dest} już istnieje. Podaj nową nazwę przez --output.")
    from aim_lang.frames.program import kind
    if kind(program) == "plan":
        raise ValueError("To program plan. Nowe propozycje wstaw poleceniem aim improve-plan.")
    if program.suffix.lower() == ".safetensors":
        data = _safetensors(program, name, candidate)
    elif program.suffix.lower() == ".onnx":
        data = _onnx(program, name, candidate)
    else:
        raise ValueError("Podaj program .safetensors lub .onnx.")
    # Przenieś całą kopię jednocześnie. Jeśli ktoś zdążył już utworzyć dest,
    # operacja przerwie się, zachowując istniejący plik.
    with TemporaryDirectory(dir=dest.parent, prefix=".aim-") as directory:
        staged = Path(directory) / "copy"
        staged.write_bytes(data)
        _publish(staged, dest)
    return dest
