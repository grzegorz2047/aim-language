"""Trening od zera i całkowitoliczbowe skalowanie wag modelu znakowego."""
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from aim_lang.core.contracts import Contract
from examples.lab7.ogonek import ALPHABET, HERE, labels, plain, records
from aim_lang.core.models import export_classifier


def train(text):
    x = records(plain(text)).astype(np.float32)
    y = labels(text)
    if not len(y) or len(np.unique(y)) != 3:
        raise ValueError("Potrzebne przykłady wszystkich trzech klas.")
    rng = np.random.default_rng(2027)
    layers = [rng.normal(0, .13, (243,64)).astype(np.float32), np.zeros(64, np.float32),
              rng.normal(0, .1, (64,3)).astype(np.float32), np.zeros(3, np.float32)]
    w, b, v, c = layers
    moments = [np.zeros_like(a) for a in layers]
    velocity = [np.zeros_like(a) for a in layers]
    step = 0
    # Adam, większa waga za pominięcie znaków rzadszych niż litery bez ogonka.
    costs = np.asarray([1., 1.2, 1.6], np.float32)
    for epoch in range(40):
        order = rng.permutation(len(y))
        rate = .007 if epoch < 25 else .002
        for start in range(0, len(y), 256):
            sample = order[start:start+256]
            data, target = x[sample], y[sample]
            h = np.maximum(0, data @ w + b)
            logits = h @ v + c
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            p[np.arange(len(sample)), target] -= 1
            p *= costs[target, None]/len(sample)
            back = (p @ v.T)*(h > 0)
            gradients = (data.T @ back + 1e-5*w, back.sum(axis=0),
                         h.T @ p + 1e-5*v, p.sum(axis=0))
            step += 1
            for a, g, m, s in zip(layers, gradients, moments, velocity):
                m[:] = .9*m + .1*g
                s[:] = .999*s + .001*g*g
                a -= rate*(m/(1-.9**step))/(np.sqrt(s/(1-.999**step)) + 1e-8)
    q0 = 127 / max(np.abs(w).max(), np.abs(b).max())
    q1 = min(127/np.abs(v).max(), 8192/(q0*max(1e-6, np.abs(c).max())))
    quantized = [(np.rint(w.T*q0), np.rint(b*q0)), (np.rint(v.T*q1), np.rint(c*(q0*q1)))]
    names = tuple(f"p{p}_{ch if ch != ' ' else 'edge'}" for p in range(9) for ch in ALPHABET)
    return export_classifier(quantized, Contract(names, ("bez_zmiany", "dodaj", "z_kreska")))[0]


if __name__ == "__main__":
    raw = train((HERE / "train.txt").read_text("utf-8"))
    (HERE / "weights.safetensors").write_bytes(raw)
    print(f"Zapisano weights.safetensors ({len(raw)} B)")
