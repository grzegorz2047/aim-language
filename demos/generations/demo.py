"""Jednorazowa symulacja na fikcyjnych danych. Zamyka i otwiera projekt po każdym etapie."""
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))

from aim_lang.learn.generations import Project
from aim_lang.learn.generations_chat import Chat


def run(folder):
    source = (HERE / "packing.gen").read_text(encoding="utf-8")
    Project.create(folder, declaration=source, simulator=True)
    for event in [(1, 3, 0, 11), (0, 3, 0, 9), (0, 0, 2, 8), (0, 0, 5, 20)]:
        q = Project(folder).propose(event, confirm=True)
        result = Project(folder).compare(q["id"], confirm=True)
        panel = result["controls"]
        print(f"{event} · błąd na 60 kontrolach {panel['before']} → {panel['after']} min")
        if result["eligible"]:
            state = Project(folder).activate(result["receipt"])
            print(state["active"], state["weights"])
        else:
            print(f"Odrzucono. Pogorszenia {panel['regressions']}.")
    chat = Chat(Project(folder))
    answer = chat.send("termin 1 3 1 15")
    print(answer["message"])
    q = Project(folder).propose((1, 1, 1, 10), confirm=True, derived=True, extend=True)
    result = Project(folder).compare(q["id"], confirm=True)
    print(f"Po dodaniu minuty za komplet zmienią się {result['diff']['changed_decisions']} odpowiedzi.")
    if result["eligible"]:
        state = Project(folder).activate(result["receipt"])
        print(state["active"], state["weights"])
        print(Chat(Project(folder)).send("termin 1 3 1 15")["message"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        run(Path(work)/"Sklep")
