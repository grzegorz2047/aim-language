"""Sprawdź podpowiedzi dla śledzonych przykładów przez .pyz lub zainstalowane AIM."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def main():
    cli = [sys.executable, "-I", str(ROOT / "dist/aim.pyz")] if sys.argv[1:] == ["pyz"] else ["aim"]
    with tempfile.TemporaryDirectory(prefix="AIM próba ", dir=ROOT / "dist") as cwd:
        folders = ["../../demos", "../../examples"]
        result = subprocess.check_output([*cli, "test", "../..", "--json"], cwd=cwd)
        report = json.loads(result)
        expected = set()
        for folder in folders:
            for path in (Path(cwd) / folder).rglob("*.test.csv"):
                csv = folder + "/" + path.relative_to(Path(cwd) / folder).as_posix()
                expected.add(("aim", "test", csv.removesuffix(".test.csv") + ".aim", csv))
        expected.add(("aim", "test", "../../demos/dojazd221/binding.json", "../../demos/dojazd221/przypadki.json"))
        expected.add(("aim", "bind", "../../demos/paczka22/binding.json", "--check"))
        commands = [tuple(entry["args"]) for key in ("skipped", "hints")
                    for entry in report[key] if entry["args"] is not None]
        if len(commands) != len(expected) or set(commands) != expected:
            raise SystemExit(f"Sprawdź brakujące, nadmiarowe lub powtórzone polecenia {expected ^ set(commands)}")
        for command in commands:
            subprocess.run([*cli, *command[1:]], cwd=cwd, check=True, timeout=90)
        print(f"Sprawdzono {len(commands)} poleceń.")


if __name__ == "__main__":
    main()
