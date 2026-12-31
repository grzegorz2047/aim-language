"""Exercise two generations of reversible phrase learning without any HTTP request."""
import argparse
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from aim_lang.learn.project import Project
from aim_lang.learn.route import Catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-demo", action="store_true", required=True,
                        help="Zatwierdzam dwie fikcyjne lekcje i ich wycofanie w tymczasowym projekcie.")
    parser.parse_args()
    catalog = Catalog(ROOT/"demos/catalog.json")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/"projekt"
        p = Project.create(path)
        def preview(text):
            proposal = catalog.execute(text=text, project=path)
            print(text, "→", proposal.get("label","ASK"), "·", proposal["status"])
            return proposal
        preview("nasz spacer")
        for text,value in (("nasz spacer","Kraków"),("nasza rozmowa","Tokio")):
            edit = p.correct(text,text,value,role="city")
            receipt = p.learn(edit, confirm=edit["token"])
            check = p.compare(receipt["id"])
            if not check["eligible"]:
                raise ValueError(check["blocks"])
            print("Zmiana odpowiedzi w próbach kontrolnych",check["changed"],"/",check["checked"])
            p.activate(receipt["id"],confirm=check["token"])
            preview(text)
        preview("nasz spacer, dziś w Warszawie")
        preview("nasz spacer")
        Project(path).revoke(1,confirm=p.withdrawal(1)["token"])
        print("Po cofnięciu pierwszej zgody")
        if any(preview(x)["status"]!="ASK" for x in ("nasz spacer","nasza rozmowa")):
            raise ValueError("Po wycofaniu nadal jest aktywna propozycja.")


if __name__=="__main__":
    main()
