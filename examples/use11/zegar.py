"""Cofnięcie czasu o dwie godziny, bez zmieniania zegara urządzenia."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aim_lang.chat.session import Chat


def demo(action="zostaw", engine="safetensors"):
    """Każdy krok ponownie otwiera ten sam profil. Zwraca odpowiedzi AIM."""
    start = int(datetime(2026, 12, 26, 12, tzinfo=timezone.utc).timestamp())
    with TemporaryDirectory() as folder:
        path = Path(folder) / "profil.json"

        def session(stamp):
            return Chat(profile=path, project="zegar", engine=engine,
                        clock=lambda: stamp, ttl_days=1)

        chat = session(start)
        chat.send("/domyslny Gdańsk")
        chat.send("/przyjmij")
        result = {"12:00 UTC · Wyjazd?": chat.ask("Wyjazd?")}
        chat = session(start - 2 * 3600)
        result["10:00 UTC · Wyjazd?"] = chat.ask("Wyjazd?")
        result["/pamiec"] = chat.send("/pamiec")
        entry = chat.profile.rows("default")[0]["id"]
        commands = {"zostaw": (), "zapomnij": ("/zapomnij domyslny",),
                    "wycofaj": (f"/wycofaj {entry}",),
                    "usun": ("/wyczysc", "/usun profil")}
        for command in commands[action]:
            result[command] = chat.send(command)
        result["12:01 UTC · Wyjazd?"] = session(start + 60).ask("Wyjazd?")
        result["Po dobie · Wyjazd?"] = session(start + 86400).ask("Wyjazd?")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--akcja", choices=("zostaw", "zapomnij", "wycofaj", "usun"), default="zostaw")
    parser.add_argument("--engine", choices=("safetensors", "onnx"), default="safetensors")
    args = parser.parse_args()
    for step, reply in demo(args.akcja, args.engine).items():
        print(f"\n> {step}\n{reply}")
