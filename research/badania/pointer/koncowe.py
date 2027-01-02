"""Losuje końcowe teksty z dokumentacji Gita według planu. Uruchomić dopiero po zamrożeniu tabeli i za zgodą użytkownika.

python koncowe.py KATALOG_GIT_DOC TOKENIZER.json TEKSTY.jsonl LISTA.json
"""
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import sys

import numpy as np

import tabela
import zapis

ILE, MINIMUM, BAJTOW, ZIARNO = 100, 80, 5000, 31
# Bardzo podobne strony, spisane z samych nazw. Zostaje pierwsza, która jest w zbiorze.
RODZINY = (("git-checkout", "git-switch", "git-restore"), ("git-cherry-pick", "git-revert"), ("git-fetch", "git-pull"),
           ("git-push", "git-send-pack"), ("git-bisect", "git-bisect-lk2009"), ("gittutorial", "gittutorial-2"),
           ("howto/recover-corrupted-blob-object", "howto/recover-corrupted-object-harder"), ("git-am", "git-apply"),
           ("git-branch", "git-tag", "git-for-each-ref"), ("git-sparse-checkout", "technical/sparse-checkout"),
           ("git-commit-graph", "technical/commit-graph", "gitformat-commit-graph"),
           ("git-multi-pack-index", "technical/multi-pack-index"), ("git-fast-export", "git-fast-import"))


def kandydaci(folder):
    """Nazwy w stałej kolejności: bez informacji o wydaniach, plików wklejanych, krótkich i powtórek z rodzin."""
    folder = Path(folder)
    pliki = {p.relative_to(folder).as_posix()[:-5]: p.read_bytes() for p in folder.rglob("*.adoc") if "RelNotes" not in p.relative_to(folder).parts}
    wklejane = {PurePosixPath(m.decode()).name for b in pliki.values() for m in re.findall(rb"^include::([^\[\r\n]+)\[", b, re.M)}
    zostaja = {k: b for k, b in pliki.items() if len(b) >= BAJTOW and PurePosixPath(k + ".adoc").name not in wklejane}
    for r in RODZINY:
        for k in [k for k in r if k in zostaja][1:]:
            del zostaja[k]
    return {k: zostaja[k] for k in sorted(zostaja)}


def losuj(pliki, tok):
    """Do 100 plików w wylosowanej kolejności. Za krótkie pomijamy."""
    nazwy, out = list(pliki), []
    for i in np.random.default_rng(ZIARNO).permutation(len(nazwy)):
        tekst = pliki[nazwy[i]].decode("utf8").replace("\r\n", "\n")
        if len(tok.encode(tekst, add_special_tokens=False).ids) >= zapis.N:
            out.append({"id": nazwy[i] + ".adoc", "zrodlo": "git", "rola": "koniec", "tekst": tekst})
        if len(out) == ILE:
            break
    if len(out) < MINIMUM:
        raise ValueError(f"tylko {len(out)} plików, sprawdzian nie rusza")
    return out


if __name__ == "__main__":
    from tokenizers import Tokenizer
    folder, tokenizer, teksty, lista = sys.argv[1:]
    pliki = kandydaci(folder)
    wybrane = losuj(pliki, Tokenizer.from_file(tokenizer))
    Path(teksty).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in wybrane), "utf8", newline="\n")
    tabela.pisz(lista, {"kandydaci": {k: sha256(b).hexdigest() for k, b in pliki.items()}, "wybrane": [r["id"] for r in wybrane]})
    print(len(pliki), len(wybrane))
