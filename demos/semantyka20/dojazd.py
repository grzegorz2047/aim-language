"""Łączenie sali kursu z przystankiem. Wszystkie dane są fikcyjne."""

from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.assistant.semantic import SemanticStudent
from aim_lang.assistant.sources import query

SOURCES = HERE / "zrodla" / "manifest.json"
TODAY = "2027-01-03"  # Symulowany dzień odczytu dokumentów.
LESSONS = (
    {"text": "Gdzie mamy zajęcia?", "intent": "sala"},
    {"text": "Jaki jest numer sali?", "intent": "sala"},
    {"text": "Gdzie wysiąść na kurs?", "intent": "przystanek"},
    {"text": "Na którym przystanku wysiąść?", "intent": "przystanek"},
    {"text": "Gdzie zaparkować?", "intent": None},
)


def route(question, *, day, group, choice=None, path=SOURCES, today=TODAY):
    """Potwierdzone pole i jawne dane rozmowy. Tylko wskazówka podlega uczeniu."""
    student = SemanticStudent(LESSONS)
    if choice is not None and choice not in ("sala", "przystanek"):
        raise ValueError("Wybierz salę albo przystanek.")
    intent = choice or student.exact(question)
    result = {"student": student.fingerprint, "intent": intent, "value": None, "steps": []}
    if not intent:
        return result | {"decision": "CLARIFY", "reason": "INTENT",
                         "suggestion": student.predict(question), "options": ["sala", "przystanek"]}
    if group not in ("A", "B"):
        return result | {"decision": "CLARIFY", "reason": "GROUP", "options": ["A", "B"]}

    manifest = sha256(path.read_bytes()).digest()

    def room_lookup():
        return query(path, scope="kurs", intent="sala", subject="ceramika",
                     day=day, condition=group, today=today)

    room = room_lookup()
    result["steps"].append(room)
    final = room
    if room["decision"] == "HIT" and intent == "przystanek":
        # Łączymy dokumenty po właściwym numerze sali dla grupy i dnia.
        final = query(path, scope="dojazd", intent="przystanek", subject=room["value"],
                      day=day, today=today)
        result["steps"].append(final)
        if room_lookup() != room or manifest != sha256(path.read_bytes()).digest():
            return result | {"decision": "ASK", "reason": "CHANGED_SOURCE", "steps": []}
    return result | {k: final[k] for k in ("decision", "reason", "value")}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Wybierz przystanek na fikcyjne zajęcia z ceramiki.")
    parser.add_argument("question", nargs="?", default="Na którym przystanku wysiąść?")
    parser.add_argument("--grupa", choices=("A", "B"))
    parser.add_argument("--dzien", default="2027-01-12")
    parser.add_argument("--cel", choices=("sala", "przystanek"), help="Twój jawny wybór celu")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        answer = route(args.question, group=args.grupa, day=args.dzien, choice=args.cel)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(answer, ensure_ascii=False))
    elif answer["reason"] == "INTENT":
        print("Wybierz --cel sala albo --cel przystanek. Możesz również zrezygnować.")
        if answer["suggestion"]:
            print("Eksperymentalna sugestia ucznia", answer["suggestion"])
    elif answer["reason"] == "GROUP":
        print("Wybierz --grupa A albo --grupa B.")
    else:
        print(f"Fikcyjny kurs ceramiki · grupa {args.grupa} · {args.dzien}")
        if answer["decision"] == "HIT":
            print(("Przystanek" if answer["intent"] == "przystanek" else "Sala"), answer["value"])
        else:
            print("Brak rozstrzygnięcia.", answer["reason"])
        for step in answer["steps"]:
            for ev in step["evidence"]:
                print(f"  {ev['source_id']} / {ev['claim_id']} → {ev['fields']['value']['quote']}")
