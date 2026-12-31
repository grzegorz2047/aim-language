"""Fikcyjny magazyn w usuwanym katalogu. Zgody demonstracyjne dotyczą tylko symulatora."""
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aim_lang.learn.evolve import Project, project_diff, summary, write_html


def run(folder):
    profile = folder/"Sklep"
    p = Project.create(profile, simulator=True)
    job = (0, 4, 2)
    if p.correct((*job, 20), unit="min")["fits"] or not p.predict(job)["fits"]:
        raise ValueError("Korekta jednorazowa nie jest oddzielona od aktywnej odpowiedzi.")
    print("Odpowiedź jednorazowa • nie. N0 nadal odpowiada • tak.")
    for event in [(0, 3, 0, 9), (0, 0, 2, 8)]:
        proposal = Project(profile).propose(event, unit="min", confirm=True)
        token = proposal["id"]
        report = Project(profile).review(token, simulate=True, confirm=True)
        preview = project_diff(profile)
        write_html(preview, folder/(proposal["candidate"]+".html"))
        print(summary(preview))
        if not report["eligible"]:
            raise ValueError("Nie udało się potwierdzić propozycji w magazynie demonstracyjnym.")
        status = Project(profile).activate(confirm=report["receipt"], replace=True)
        print(f"Włączono {status['active']} • zmieniono {status['switched']} decyzji.\n")
    output = folder/"program"
    p = Project(profile)
    p.export(output, confirm=status["revision"])
    print("Sprawdzono wejść na format", p.verify(output)["checked_per_format"])
    if p.predict(job)["fits"] or not p.predict((0, 4, 3))["fits"]:
        raise ValueError("Program nie zachował wyjątku.")
    p.revoke(status["versions"][0], confirm=True)
    restored = Project(profile)
    if restored.status()["active"] != "N0" or not restored.predict(job)["fits"]:
        raise ValueError("Po wycofaniu N1 pozostała zależna odpowiedź.")
    print("Wycofano N1 wraz z N2. Po restarcie działa N0.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        run(Path(work))
