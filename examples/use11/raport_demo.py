"""Demo przypietego raportu (10.2) bez nadpisywania pliku zrodlowego."""
import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aim_extensions import Artifact

WIRE = struct.Struct("<HHBB4H4H4H4B")


def pack_query(pinned_doc, pinned_ver, history_cut, pinned_alive, candidates):
    padded = list(candidates[:4]) + [(0, 0, 0, 0)] * max(0, 4 - len(candidates))
    docs = [c[0] for c in padded]
    vers = [c[1] for c in padded]
    vals = [c[2] for c in padded]
    trusts = [c[3] for c in padded]
    return WIRE.pack(pinned_doc, pinned_ver, history_cut, pinned_alive, *docs, *vers, *vals, *trusts)


def run_query(artifact, raw):
    batch = np.frombuffer(raw, np.uint8).reshape(1, WIRE.size)
    out, length, status = artifact.run(batch)
    if int(status[0]) != 0:
        raise ValueError(f"Model odrzucil zapytanie status={int(status[0])}")
    return bytes(out[0, :int(length[0])]).decode("utf-8")


def run_scenarios(data_path=None, model_path=None):
    data = json.loads(Path(data_path or (HERE / "raporty_demo.json")).read_text("utf-8"))
    docs = data.get("documents")
    if not isinstance(docs, list) or not (1 <= len(docs) <= 4):
        raise ValueError("Plik raportow musi zawierac od 1 do 4 dokumentow w polu 'documents'.")
    artifact = Artifact.open(model_path or (HERE / "raport.onnx"))
    full_cands = [(d["doc_id"], d["version"], d["value"], int(d["trusted"])) for d in docs]
    cut_cands = full_cands[1:] + full_cands[:1]
    others = [c for c in full_cands if not (c[0] == 101 and c[1] == 2)]
    untrusted_cands = [(101, 2, 9999, 0)] + others[:3]
    deleted_cands = others
    scenarios = [
        ("przed_skroceniem", pack_query(101, 2, 0, 1, full_cands)),
        ("po_skroceniu_sasiedni_pierwszy", pack_query(101, 2, 1, 1, cut_cands)),
        ("podmiana_nieufnym_kandydatem", pack_query(101, 2, 1, 1, untrusted_cands)),
        ("usunieto_przypiety_raport", pack_query(101, 2, 1, 0, deleted_cands)),
        ("brak_przypiecia", pack_query(0, 0, 0, 0, full_cands)),
    ]
    return [(name, run_query(artifact, raw)) for name, raw in scenarios]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=HERE / "raporty_demo.json")
    parser.add_argument("--format", choices=("onnx", "safetensors"), default="onnx")
    args = parser.parse_args(argv)
    for name, text in run_scenarios(args.docs, HERE / f"raport.{args.format}"):
        print(f"{name:32} -> {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
