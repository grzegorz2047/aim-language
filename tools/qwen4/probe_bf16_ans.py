"""Compare every tied-table record with its pinned AIMON Zstd-1 representation.

Size-only experiment. Never writes a replacement archive or invokes inference.
"""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import bf16_ans, inline_pack as archive
from tools.qwen4.atomic import write_report
from tools.qwen4.dense_hf import _snapshot


@dataclass(frozen=True)
class _Sample:
    archive_sha256: str
    model_sha256: str
    table_sha256: str
    offset: int
    length: int
    blocks: int


# model.embed_tokens.weight in the pinned FP32 SmolLM2, 49152 x 576 values.
_SMOL = _Sample("5361ca88f47af714d125198794c568d8cb12449b7dc02a40341f24f933ddb9da",
                "1e790f1d6fac94097a6516ed1f07c29049097271d536d538562cd31ffc011a71",
                "99d5936a7c7d5d021c2ee186608a1a6c07635344e2be6aeccb3dc7ee1ecbbf90",
                113290, 113246208, 27)
_TARGET = 4
# Experimental tag confined to this probe. It is not a production AIMON mode.
_TAG = 255


def _records(stream, sample):
    digest = sha256()

    def read(n):
        data = stream.read(n)
        if len(data) != n:
            raise ValueError("Truncated AIMON file")
        digest.update(data)
        return data

    magic, size = archive._PREFIX.unpack(read(archive._PREFIX.size))
    end = sample.offset + sample.length
    if magic != archive._MAGIC or end > size:
        raise ValueError("Invalid archive or table range")
    cursor = 0
    while cursor < size:
        header = read(archive._RECORD.size)
        mode, n, stored = archive._layout(header)
        data = read(stored)
        if cursor + n > size:
            raise ValueError("Oversized AIMON record")
        if cursor < end and cursor + n > sample.offset:
            if cursor < sample.offset or cursor + n > end:
                raise ValueError("Sample boundary cuts an AIMON record")
            yield cursor, mode, header + data
        cursor += n
    if read(32).hex() != sample.model_sha256 or stream.read(1) or digest.hexdigest() != sample.archive_sha256:
        raise ValueError("Expected the pinned AIMON archive and model")


def _trial(path, sample):
    rows = []
    original, restored, encoded = sha256(), sha256(), sha256()
    with Path(path).open("rb") as stream:
        stamp = _snapshot(os.fstat(stream.fileno()))
        for offset, mode, record in _records(stream, sample):
            raw = bytes(archive._decode(record))
            payload = bf16_ans.encode(raw)
            header = archive._RECORD.pack(_TAG, len(raw), len(payload))
            decoded = bf16_ans.decode(payload, len(raw))
            if decoded != raw:
                raise ValueError(f"Different table bytes at ONNX offset {offset}")
            original.update(raw)
            restored.update(decoded)
            encoded.update(header)
            encoded.update(payload)
            rows.append(dict(offset=offset, raw_bytes=len(raw), baseline_mode=archive._MODES[mode],
                             baseline_bytes=len(record), candidate_bytes=len(header)+len(payload)))
        if _snapshot(os.fstat(stream.fileno())) != stamp or _snapshot(Path(path).stat()) != stamp:
            raise ValueError("Archive changed during inspection")
    if (len(rows) != sample.blocks or sum(r["raw_bytes"] for r in rows) != sample.length
            or original.hexdigest() != sample.table_sha256 or restored.digest() != original.digest()):
        raise ValueError("Incomplete or unexpected table")
    baseline = sum(r["baseline_bytes"] for r in rows)
    candidate = sum(r["candidate_bytes"] for r in rows)
    return dict(schema="aimonnx-bf16-ans-probe-v1", diagnostic_only=True, optimization_accepted=False,
                archive_sha256=sample.archive_sha256, model_sha256=sample.model_sha256,
                table_sha256=original.hexdigest(), restored_sha256=restored.hexdigest(),
                candidate_records_sha256=encoded.hexdigest(), exact=True,
                raw_bytes=sample.length, baseline_bytes=baseline, candidate_bytes=candidate,
                saved_bytes=baseline-candidate, saved_percent=100*(baseline-candidate)/baseline,
                target_percent=_TARGET, meets_target=100*candidate <= (100-_TARGET)*baseline,
                record_header_bytes=archive._RECORD.size, blocks=rows,
                scope="One tied table only. Both sizes include each record header and complete payload. "
                      "Common archive prefix and trailer excluded. No inference, RAM or speed claim.")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
            raise ValueError("Choose a new report in an existing directory")
        report = _trial(args.archive, _SMOL)
        write_report(args.output, report)
    except Exception as exc:
        print(f"Cannot measure the embedding table: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: v for k, v in report.items() if k != "blocks"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
