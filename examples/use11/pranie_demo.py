"""Odtwarzanie historii zdarzen pralki przez model AIM pranie.{onnx,safetensors}."""
import argparse
import csv
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aim_lang.records.extensions import Artifact

STATE_RE = re.compile(r"^(WAIT|IGNORE|PENDING|ALARM|SYNC) state=([01]),([0-2]),([01]),([01])$")


def parse_output(text):
    match = STATE_RE.match(text)
    if not match:
        raise ValueError(f"Nieoczekiwana odpowiedz modelu pranie: {text!r}")
    action = match.group(1)
    state = tuple(int(match.group(i)) for i in range(2, 6))
    return action, state


def replay(csv_path, model_path=None):
    artifact = Artifact.open(model_path or (HERE / "pranie.onnx"))
    scenarios = {}
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            scenarios.setdefault(row["scenario"], []).append(row)

    summary = {}
    for name, steps in scenarios.items():
        confirmed, streak, alarm_sent, offline = 0, 0, 0, 0
        events = []
        alarms = 0
        ignored = 0
        for row in steps:
            persisted = int(row["persisted_run"])
            event = int(row["event"])
            payload = np.array([[confirmed, streak, alarm_sent, offline, persisted, event]], np.uint8)
            out, length, status = artifact.run(payload)
            if int(status[0]) != 0:
                raise ValueError(f"Model odrzucil krok {name}#{row['step']} status={int(status[0])}")
            text = bytes(out[0, :int(length[0])]).decode("utf-8")
            action, (confirmed, streak, alarm_sent, offline) = parse_output(text)
            alarms += int(action == "ALARM")
            ignored += int(action == "IGNORE")
            events.append({"step": int(row["step"]), "event": event, "action": action,
                           "state": (confirmed, streak, alarm_sent, offline), "note": row["note"]})
        summary[name] = {"alarms": alarms, "ignored": ignored, "steps": events}
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=HERE / "pranie_historia.csv")
    parser.add_argument("--format", choices=("onnx", "safetensors"), default="onnx")
    args = parser.parse_args(argv)
    result = replay(args.history, HERE / f"pranie.{args.format}")
    for name, info in result.items():
        print(f"[{name}] alarmy={info['alarms']}, zablokowane={info['ignored']}")
        for item in info["steps"]:
            print(f"  krok {item['step']} (ev={item['event']}) -> {item['action']:7} state={item['state']}  {item['note']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
