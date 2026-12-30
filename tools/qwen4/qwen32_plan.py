"""Verify an AIMIQ1 plan against the pinned tensor TSV, without opening any GGUF.

Only a plan's local basename can select its expected GGUF name. Bytes from the
plan never supply paths, offsets for I/O, or code to execute.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.qwen4 import qwen32_verify as weights


# Independent reference for the same graph with the original session's basename.
Q32_PLAN_SHA256 = "1081c543644325abfcdd8bec82e294ff4cdaa3384b4248958b8d6b3eef052e65"


def _small_file(path):
    for part in (*reversed(path.parents), path):
        if part.is_symlink() or (hasattr(part, "is_junction") and part.is_junction()):
            raise ValueError(f"Unexpected link in {path.name}")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 256 << 10:
        raise ValueError(f"Expected a small regular file for {path.name}")
    with path.open("rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise ValueError(f"Input changed while opening {path.name}")
        data = stream.read(info.st_size + 1)
    if len(data) != info.st_size or not os.path.samestat(info, path.lstat()):
        raise ValueError(f"Input changed during verification of {path.name}")
    return data


def _body(records):
    # Native bindings use file order and an explicit ne1=1 for rank-one vectors.
    lines = []
    for t, digest in sorted(records, key=lambda row: row[0].offset):
        cols = t.shape[1] if len(t.shape) == 2 else 1
        lines.append(f"{t.name} {t.typ} {t.shape[0]} {cols} {t.offset} {t.size} {digest}\n")
    return "".join(lines).encode("ascii")


def _header(filename):
    return f"AIMIQ1 {filename} {weights.MODEL_BYTES} {weights.MODEL_SHA256} 152064\n".encode("ascii")


def verify_plan(plan: Path, manifest: Path) -> dict:
    if ".." in plan.name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.plan", plan.name):
        raise ValueError("Expected a plain ASCII .plan basename")
    rows = weights.parse_manifest(_small_file(manifest))
    body = _body(rows)
    normalized = sha256(_header("q32.gguf") + body).hexdigest()
    if normalized != Q32_PLAN_SHA256:
        raise ValueError("Unexpected normalized q32.plan digest")
    filename = plan.with_suffix(".gguf").name
    actual = _small_file(plan)
    expected = _header(filename) + body
    if actual != expected:
        # Locate a damaged row without parsing untrusted fields.
        first = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                     min(len(actual), len(expected)))
        line = expected.count(b"\n", 0, first) + 1
        raise ValueError(f"AIMIQ1 plan differs from the pinned inventory at line {line}")
    return dict(scope="plan_and_manifest_only", gguf_name=filename, weight_bytes_read=0,
                tensors=len(rows), manifest_sha256=weights.MANIFEST_SHA256,
                plan_sha256=sha256(actual).hexdigest(), normalized_plan_sha256=normalized)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        result = verify_plan(args.plan, args.manifest)
    except (ValueError, OSError) as exc:
        print(f"Qwen2.5-32B plan verification failed. {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
