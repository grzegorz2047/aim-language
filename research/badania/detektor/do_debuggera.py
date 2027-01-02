"""Zamień wyniki pomiaru na plik findings.json dla debuggera sieci. Użycie: do_debuggera.py KATALOG_WYNIKÓW PLIK

Nie należy do zamrożonego pomiaru: niczego nie liczy, tylko przepisuje listy."""
import json
import sys
from pathlib import Path

RODZAJ = {"wynik głowic": "repeated_output", "uwaga głowic": "repeated_attention", "neurony": "repeated_neuron",
          "kopiowanie": "copying", "dopasowanie": "matching", "połączenia": "connection"}
CZYTA = {"q": lambda i: f"L{i // 9}.Q{i % 9}", "k": lambda i: f"L{i // 3}.K{i % 3}", "v": lambda i: f"L{i // 3}.V{i % 3}",
         "o": lambda i: f"L{i // 9}.H{i % 9}", "g": lambda i: f"L{i}.MLP.gate", "u": lambda i: f"L{i}.MLP.up", "dn": lambda i: f"L{i}.MLP.down"}


def nazwa(r, x):
    if r == "połączenia":
        return CZYTA[x[0]](x[1])
    return f"L{x // 1536}.N{x % 1536}" if r == "neurony" else f"L{x // 9}.H{x % 9}"


def wpisy(kat):
    out = []
    for krok, przebieg in (("prawdziwe-zwykly", "any"), ("prawdziwe-wlasne", "own")):
        listy = json.loads((Path(kat) / f"{krok}.json").read_text(encoding="utf-8"))["listy"]
        for r, kind in RODZAJ.items():
            prog = 1.5 if r == "połączenia" else .3
            for a, b, z, s in listy[r]:
                if abs(s) >= prog:
                    jedna = r in ("kopiowanie", "dopasowanie")
                    out.append({"kind": kind, "a": nazwa(r, a), "b": None if jedna else nazwa(r, b), "strength": round(s, 4),
                                "certainty": f"z = {z:.1f}", "pass": przebieg,
                                "note": "Podobieństwo wag, nie dowód działania." + (" Siła: ile razy więcej sygnału niż z przypadku." if r == "połączenia" else "")})
    return out


if __name__ == "__main__":
    x = wpisy(sys.argv[1])
    Path(sys.argv[2]).write_text("[\n" + ",\n".join(json.dumps(w, ensure_ascii=False) for w in x) + "\n]\n", encoding="utf-8", newline="\n")
    print(len(x))
