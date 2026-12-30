"""Private DirectML verifier for sycl_smol.py. JSON on stdin/stdout, no model downloads."""
from hashlib import sha256
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def original(io, ids, steps):
    import numpy as np

    io.reset()
    tokens, hashes = [], []
    for i in range(steps):
        io.control = i == 0
        pos = len(ids) + i
        window = ids if i == 0 else tokens[-1:]
        scores = io.step(dict(
            input_ids=np.asarray([window], dtype="<i8"),
            position_ids=np.arange(pos - len(window), pos, dtype="<i8")[None, :],
            attention_mask=(np.arange(256) < pos).astype("<i8")[None, :]))
        if (scores.shape != (1, len(window), 49152) or scores.dtype != np.dtype("<f4")
                or not scores.flags.c_contiguous or not np.isfinite(scores).all()):
            raise ValueError("Invalid DirectML logits")
        row = scores[0, -1]
        if row.min() == row.max():
            raise ValueError("Constant DirectML logits")
        tokens.append(int(row.argmax()))
        hashes.append(sha256(row).hexdigest())
        del row, scores
    return dict(prompt_ids=ids, tokens=tokens, logits_sha256=hashes)


def verify(model, tokenizer, data):
    from tokenizers import Tokenizer
    from tools.qwen4 import probe_smol_reference as ref, smol_mapped, sycl_prepare, sycl_smol

    if ref.smol.ort.__version__ != "1.24.4" or ref.CAPACITY != 256 or ref.smol.MODEL != sycl_prepare.MODEL:
        raise ValueError("Expected the pinned SmolLM2 on ONNX Runtime DirectML 1.24.4")
    tok = Tokenizer.from_str(sycl_prepare.read_tokenizer(tokenizer).decode("utf8"))
    requests = sycl_smol.inputs(tok, data["prompts"], data["steps"])
    with open(model, "rb", opener=smol_mapped._read_only_handle):
        before = ref.pin(model)
        io = ref.StableIO(ref.smol._session(str(model), 0, capture=True), ref.CAPACITY)
        results = [original(io, ids, data["steps"]) for ids in requests]
        if before != ref.pin(model):
            raise ValueError("The ONNX file changed during verification")
    return results


if __name__ == "__main__":
    try:
        result = verify(Path(sys.argv[1]), Path(sys.argv[2]), json.load(sys.stdin.buffer))
        print(json.dumps(result, allow_nan=False))
    except Exception as exc:
        print(f"DirectML verification failed: {exc}", file=sys.stderr)
        sys.exit(2)
