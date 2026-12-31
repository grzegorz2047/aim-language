"""Wylicz wagi najbliższej próbki w zadanej palecie RGB."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from aim_lang.core.contracts import Contract
from examples.lab5.palette import RGB, SWATCHES
from aim_lang.core.models import export_classifier


HERE = Path(__file__).resolve().parent


def classifier():
    # Wspólną wszystkim klasom normę wejścia można pominąć przy wybieraniu maksimum.
    samples = RGB.astype(np.float32)
    weights = samples * np.array([3, 6, 2], dtype=np.float32)
    bias = -(samples * weights).sum(axis=1)
    shift = 2 * weights.sum(axis=1)
    enabled = np.eye(len(samples), dtype=np.float32) * 1_000_000
    w = np.column_stack((2*weights, shift, -15*shift, enabled))
    features = ("red", "green", "blue", "offset", "level") + tuple(f"use_{i}" for i in range(24))
    contract = Contract(features, tuple(name for name, _ in SWATCHES))
    return export_classifier([(w, bias)], contract)[0]


if __name__ == "__main__":
    (HERE / "swatch.safetensors").write_bytes(classifier())
    print("Zapisano swatch.safetensors")
