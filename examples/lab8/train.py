"""Autorski generator par i trening małej sieci bez odczytu zdjęć użytkownika."""
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from aim_lang.core.contracts import Contract
from examples.lab8.dublety import HERE, descriptors, residual
from aim_lang.core.models import export_classifier


def scenes(rng, n):
    """Syntetyczne obrazy 8 × 8 z tłem, gradientem i dwoma obszarami koloru."""
    y, x = np.indices((8, 8), dtype=np.float32)[..., None]
    tone = rng.uniform(45, 205, (n, 1, 1, 3))
    gradient = rng.normal(0, 10, (2, n, 1, 1, 3))
    image = tone + (x-3.5)*gradient[0] + (y-3.5)*gradient[1]
    image += rng.normal(0, 6, (n, 8, 8, 3))
    for _ in range(2):
        a, b = rng.uniform(1, 7, (2, n, 1, 1, 1))
        inside = (x-a)**2+(y-b)**2 < rng.uniform(2, 12, (n, 1, 1, 1))
        image += inside * rng.normal(0, 50, (n, 1, 1, 3))
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def examples(seed, n):
    """Cztery rodzaje zmian oraz cztery rodzaje różnych ujęć."""
    rng = np.random.default_rng(seed)
    left = scenes(rng, n)
    source = left.astype(np.float32)
    groups = np.arange(n) % 8
    right = source.copy()
    # Łagodne zmiany tego samego obrazu.
    right[groups == 0] += rng.uniform(-3, 3, right[groups == 0].shape)
    mask = groups == 1
    right[mask] += rng.uniform(-28, 28, (mask.sum(), 1, 1, 1))
    mask = groups == 2
    right[mask] = ((right[mask]-128)*rng.uniform(.82, 1.18, (mask.sum(), 1, 1, 1)) + 128
                   + rng.normal(0, 2, right[mask].shape))
    mask = groups == 3
    right[mask] += rng.uniform(-20, 20, (mask.sum(), 1, 1, 3))
    right[mask] += rng.normal(0, 2, right[mask].shape)
    # Odrębne obrazy, odbicie, wyraźnie zmieniony fragment lub nowe tło.
    mask = groups == 4
    right[mask] = scenes(rng, mask.sum())
    mask = groups == 5
    right[mask] = source[mask, :, ::-1]
    for i in np.flatnonzero(groups == 6):
        x, y = rng.integers(0, 6, 2)
        right[i, y:y+3, x:x+3] = rng.integers(0, 256, (1, 1, 3))
    mask = groups == 7
    right[mask] = .65*right[mask] + .35*scenes(rng, mask.sum())
    right = np.clip(np.rint(right), 0, 255).astype(np.uint8)
    return residual(descriptors(left), descriptors(right)), (groups < 4).astype(np.uint8)


def train(seed=804):
    rows, target = examples(seed, 8192)
    x = rows.astype(np.float32)/32
    rng = np.random.default_rng(seed)
    parameters = [rng.normal(0, .13, (128, 24)).astype(np.float32), np.zeros(24, np.float32),
                  rng.normal(0, .2, (24, 2)).astype(np.float32), np.zeros(2, np.float32)]
    w, b, v, c = parameters
    m = [np.zeros_like(p) for p in parameters]
    s = [np.zeros_like(p) for p in parameters]
    step = 0
    for epoch in range(28):
        order = rng.permutation(len(x))
        for i in range(0, len(x), 256):
            sample = order[i:i+256]
            batch, labels = x[sample], target[sample]
            h = np.maximum(0, batch @ w + b)
            logits = h @ v + c
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            p[np.arange(len(p)), labels] -= 1
            p /= len(p)
            dh = (p @ v.T)*(h > 0)
            gradients = (batch.T @ dh + 1e-4*w, dh.sum(axis=0),
                         h.T @ p + 1e-4*v, p.sum(axis=0))
            step += 1
            rate = .005 if epoch < 20 else .001
            for param, grad, a, r in zip(parameters, gradients, m, s):
                a[:] = .9*a+.1*grad
                r[:] = .999*r+.001*grad**2
                param -= rate*(a/(1-.9**step))/(np.sqrt(r/(1-.999**step))+1e-8)
    # Całkowite wartości w float32. Suma logitów pozostaje dokładna.
    first = min(8/np.abs(w).max(), 8192/(32*max(1e-6, np.abs(b).max())))
    second = min(8/np.abs(v).max(), 131072/(32*first*max(1e-6, np.abs(c).max())))
    layers = [(np.rint(first*w.T), np.rint(first*32*b)),
              (np.rint(second*v.T), np.rint(first*32*second*c))]
    names = tuple(f"{channel}_{i}" for channel in ("light", "color") for i in range(64))
    return export_classifier(layers, Contract(names, ("different", "inspect")))[0]


if __name__ == "__main__":
    raw = train()
    (HERE / "weights.safetensors").write_bytes(raw)
    print(f"Zapisano weights.safetensors ({len(raw)} B)")
