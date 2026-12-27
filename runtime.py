"""Wykonanie modelu AIM na CPU. Ten plik nie zależy od kompilatora."""

import numpy as np


def infer(weights, data: bytes = b"", trace=None) -> bytes:
    """Jeden krok sieci emituje najwyżej jeden bajt."""
    h, W, b, V = (weights[name] for name in ("h0", "W", "b", "V"))
    H, R = h.size, b.size
    if (h.shape != (H,) or b.shape != (R,) or W.shape != (H + 9, R)
            or V.shape != (R, H + 11) or not H or not R):
        raise ValueError("Kształty tensorów nie pasują do architektury AIM.")
    if any(t.dtype != np.float32 for t in (h, W, b, V)):
        raise ValueError("AIM wymaga tensorów float32.")

    # 0..255 to bajty, 256 oznacza koniec wejścia. Najmłodszy bit jest pierwszy.
    bits = ((np.arange(257)[:, None] >> np.arange(9)) & 1).astype(np.float32)
    powers = (1 << np.arange(8)).astype(np.float32)
    result = bytearray()
    cursor = 0
    for step in range(H * (len(data) + 1)):
        token = data[cursor] if cursor < len(data) else 256
        x = np.concatenate((h, bits[token]))
        hidden = np.maximum(0, x @ W + b)
        z = hidden @ V
        emit, advance, halt = z[-3:]
        byte = int(z[H:H + 8] @ powers) if emit else None
        if trace is not None:
            trace(step, cursor, h, byte, advance, halt)
        h = z[:H]
        if emit:
            result.append(byte)
        if advance:
            if cursor == len(data):
                raise ValueError("Model przekroczył koniec wejścia.")
            cursor += 1
        if halt:
            return bytes(result)
    raise ValueError("Model nie zwrócił sygnału STOP w limicie kroków.")


def infer_onnx(path, data: bytes) -> bytes:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    output, = session.run(["output"], {"input": np.frombuffer(data, np.uint8)})
    return output.tobytes()
