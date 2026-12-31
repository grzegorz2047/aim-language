"""Build the same closed, standalone pages used by the CLI and the offline release."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aim_lang.tools.page import page
from aim_lang.records.schema import Schema
from aim_lang.tools.table import describe, build
from demos.lekcje.ocena import assess, report
from tools.pages_home import with_home


def render():
    table = ROOT / "demos/tabela"
    teaching = ROOT / "demos/lekcje"
    data, excluded = assess()
    scores = report(data)
    if scores["passed"] or excluded:
        raise ValueError("Zweryfikuj opis zamrożonej próby.")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    yield "lekcje15", (teaching/"raport.html").read_text("utf8").replace("@DATA@", payload)
    yield "tabela", with_home(build(describe(table/"spis.csv"))[0],
                              "<header><b>AIM &nbsp; / &nbsp; ", "<header><b>{home} &nbsp; / &nbsp; ")


def fixtures():
    """Strony tworzone przez aim pack i aim schema. Sprawdza je pages_15.mjs, ale nie trafiają na witrynę."""
    table, delivery = ROOT / "demos/tabela", ROOT / "demos/grocy"
    yield "klucze", build(describe(table/"klucze.csv"), "Zwrot kluczy")[0]
    yield "licznik", build(describe(table/"licznik.csv"), "Odczyty licznika")[0]
    yield "wybor", page(table/"wybor.aim", title="Która oferta jest tańsza?")[0]
    yield "dostawa", Schema((delivery/"dostawa.aim").read_text("utf8"),
                             units=json.loads((delivery/"units.json").read_bytes())).form()


if __name__ == "__main__":
    out = ROOT/"dist/pages-catalog"
    for folder, pages in ((out, render()), (out/"testowe", fixtures())):
        folder.mkdir(exist_ok=True, parents=True)
        for name, contents in pages:
            (folder/(name+".html")).write_bytes(contents.encode())
