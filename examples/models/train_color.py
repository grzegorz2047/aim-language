"""Trening klasyfikatora RGB dla AIM na syntetycznych próbkach, bez pobierania danych.

Klasy to 0 czarny, 1 biały, 2 czerwony, 3 zielony, 4 niebieski i 5 żółty.
Każda próbka powstaje z jednego z sześciu wzorców RGB. W treningu przesuwamy
każdy kanał o 1–80 jednostek w stronę środka skali. Do walidacji losujemy
odchylenia 1–100, w tym co najmniej jedno powyżej 80. Zbiory są rozłączne.

Domyślnie uczymy sieć z 12 neuronami ReLU na próbkach z ziarnem 1234.
Opcja --alt uczy wyłącznie klasyfikator liniowy na próbkach z ziarnem 2026.
Oba modele używają 250 kroków spadku gradientowego na całym zbiorze.
Wagi zawierają przeskalowanie wejścia z zakresu 0–255 do zakresu od −1 do 1.

Model rozpoznaje pojedyncze trójki RGB. Zwraca sześć logitów w kolejności klas.
Nie ma klasy „inne”, więc nawet dla szarości lub fioletu wybierze jeden
z sześciu kolorów. Wynik walidacji dotyczy tylko opisanych próbek.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from safetensors.numpy import save_file


COLORS = np.array([
    [0, 0, 0], [255, 255, 255], [255, 0, 0],
    [0, 255, 0], [0, 0, 255], [255, 255, 0],
])


def samples(seed, validation=False):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(COLORS)), 128)
    noise = rng.integers(1, 101 if validation else 81, (len(labels), 3))
    if validation:
        channel = rng.integers(0, 3, len(labels))
        noise[np.arange(len(labels)), channel] = rng.integers(81, 101, len(labels))
    return np.abs(COLORS[labels] - noise), labels


def loss_gradient(logits, target):
    """Gradient średniej entropii krzyżowej względem logitów."""
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True) - target) / len(target)


def train():
    rgb, labels = samples(seed=1234)
    x = rgb * 2 / 255.0 - 1
    target = np.eye(6)[labels]
    rng = np.random.default_rng(42)
    w0 = rng.standard_normal((12, 3)) * np.sqrt(2 / 3)
    b0 = np.zeros(12)
    w1 = rng.standard_normal((6, 12)) * np.sqrt(2 / 12)
    b1 = np.zeros(6)

    # Pełna partia danych, entropia krzyżowa, krok gradientowy 0,5.
    for _ in range(250):
        hidden = np.maximum(0, x @ w0.T + b0)
        logits = hidden @ w1.T + b1
        gradient = loss_gradient(logits, target)
        back = (gradient @ w1) * (hidden > 0)
        w1 -= 0.5 * (gradient.T @ hidden)
        b1 -= 0.5 * gradient.sum(axis=0)
        w0 -= 0.5 * (back.T @ x)
        b0 -= 0.5 * back.sum(axis=0)

    # Włącz przeskalowanie wejścia do pierwszej warstwy. AIM podaje zwykłe RGB.
    return {
        "layers.0.weight": (w0 * (2 / 255)).astype(np.float32),
        "layers.0.bias": (b0 - w0.sum(axis=1)).astype(np.float32),
        "layers.1.weight": w1.astype(np.float32),
        "layers.1.bias": b1.astype(np.float32),
    }


def train_linear():
    """Regresja logistyczna dla sześciu klas, z zerowym stanem początkowym."""
    rgb, labels = samples(seed=2026)
    x = rgb * 2 / 255.0 - 1
    target = np.eye(6)[labels]
    w = np.zeros((6, 3))
    b = np.zeros(6)
    for _ in range(250):
        gradient = loss_gradient(x @ w.T + b, target)
        w -= 0.5 * (gradient.T @ x)
        b -= 0.5 * gradient.sum(axis=0)

    return {
        "layers.0.weight": (w * (2 / 255)).astype(np.float32),
        "layers.0.bias": (b - w.sum(axis=1)).astype(np.float32),
    }


def export_onnx(weights):
    graph = helper.make_graph(
        [
            helper.make_node("Gemm", ["input", "layers.0.weight", "layers.0.bias"],
                             ["hidden"], transB=1),
            helper.make_node("Relu", ["hidden"], ["active"]),
            helper.make_node("Gemm", ["active", "layers.1.weight", "layers.1.bias"],
                             ["output"], transB=1),
        ],
        "AIM RGB",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 6])],
        initializer=[numpy_helper.from_array(w, key) for key, w in weights.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--alt", action="store_true", help="Zapisz tylko liniowy model color_alt.safetensors")
    args = parser.parse_args()
    directory = args.output_dir
    weights = train_linear() if args.alt else train()
    rgb, labels = samples(seed=888, validation=True)
    logits = rgb.astype(np.float32) @ weights["layers.0.weight"].T + weights["layers.0.bias"]
    if not args.alt:
        logits = np.maximum(0, logits) @ weights["layers.1.weight"].T + weights["layers.1.bias"]
    correct = np.count_nonzero(logits.argmax(axis=1) == labels)
    print(f"Walidacja RGB: {correct}/{len(labels)} ({correct / len(labels):.2%})")
    if correct < 0.99 * len(labels):
        raise SystemExit("Trafność poniżej 99%. Nie zapisano modelu.")
    directory.mkdir(parents=True, exist_ok=True)
    if args.alt:
        save_file(weights, str(directory / "color_alt.safetensors"))
        return
    model = export_onnx(weights)
    save_file(weights, str(directory / "color.safetensors"))
    onnx.save(model, directory / "color.onnx")


if __name__ == "__main__":
    main()
