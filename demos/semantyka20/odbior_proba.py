"""Zamrożone 20 lekcji i predykcje na pytaniach dostarczonych w JSONL."""
from pathlib import Path
import hashlib
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aim_lang.assistant.semantic import SemanticStudent

SEEDS = {
    "termin_odbioru": [
        "Kiedy odbiorą papier z Lipowej?",
        "W jakim terminie wywożą szkło na Sosnowej?",
        "Którego dnia przyjadą po bio z Lipowej?",
        "Podaj datę odbioru makulatury z Sosnowej.",
        "Jaki jest dzień zbiórki szkła?",
    ],
    "termin_wystawienia": [
        "Kiedy wystawić papier na Lipowej?",
        "Do której godziny mam wynieść pojemnik na szkło?",
        "Na kiedy przygotować worki przed domem?",
        "O której wystawić odpady bio z Sosnowej?",
        "Ile wcześniej trzeba wystawić kubły na odpady?",
    ],
    "ilosc": [
        "Ile papieru odbiorą z Lipowej?",
        "Jaki jest limit worków na bio?",
        "Jaką ilość szkła zabiorą?",
        "Ile kilogramów makulatury mogę oddać?",
        "Czy przyjmą trzy pojemniki szkła?",
    ],
    None: [
        "Nie chcę znać terminu wywozu.",
        "Co wrzucić do papieru?",
        "Gdzie segregować szkło na Lipowej?",
        "Kiedy odbiór z Lipowej w lutym?",
        "Jeżeli spadnie śnieg, to kiedy odbiór bio?",
    ],
}


def student():
    return SemanticStudent([{"intent": key, "text": text} for key, texts in SEEDS.items() for text in texts])


if __name__ == "__main__":
    model = student()
    if len(sys.argv) == 1:
        print(model.fingerprint)
        for file in (__file__, sys.modules["aim_lang.assistant.semantic"].__file__):
            print(Path(file).name, hashlib.sha256(Path(file).read_bytes()).hexdigest())
    else:
        with Path(sys.argv[1]).open(encoding="utf-8") as rows, Path(sys.argv[2]).open("x", encoding="utf-8") as out:
            for row in map(json.loads, rows):
                prediction = model.predict(row["question"])
                print(json.dumps({"id": row["id"], "pred_intent": prediction or "ASK"}), file=out)
