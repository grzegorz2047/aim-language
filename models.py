"""Import lokalnych wag klasyfikatora podczas kompilacji programu AIM."""

from pathlib import Path

from runtime import read_layers


def load_model(path):
    """Odczytaj same parametry. Plik nie jest wykonywany przy kompilacji."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".safetensors", ".onnx"):
        raise ValueError("Model musi mieć rozszerzenie .safetensors lub .onnx.")
    if not path.is_file():
        raise ValueError(f"Nie znaleziono pliku modelu {str(path)!r}.")
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Plik modelu przekracza 8 MiB.")
    data = path.read_bytes()
    if suffix == ".onnx":
        from model_onnx import read_onnx

        params = {}
        for i, (weight, bias) in enumerate(read_onnx(data)):
            params[f"layers.{i}.weight"] = weight
            params[f"layers.{i}.bias"] = bias
    else:
        from safetensors.numpy import load

        try:
            params = load(data)
        except Exception as error:
            raise ValueError("Nie można odczytać wag klasyfikatora SafeTensors.") from error
        if set(params) == {"weight", "bias"}:
            params = {"layers.0." + k: v for k, v in params.items()}
    return read_layers(params)
