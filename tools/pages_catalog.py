"""Build the static catalogue and separate, unpublished native ONNX test vectors."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.pages_compile import EXAMPLES, compile_example, iter_examples

STAGE = ROOT / "dist/pages-catalog"
APPS = {
    **{"use13/"+k: "./nauka.html#"+k for k in
       ("odjazd", "miary", "krok", "lista", "okno", "cofnij", "talie", "podpowiedz")},
    "lab5/mosaic": "./mozaika.html",
    "lab10/rysik": "./rysik.html",
    "offers/porownaj": "./oferty.html",
    "lab9/gap": "./pracownia.html#pauza",
    "lab8/pairs": "./pracownia.html#dublety",
    "roadmap10/pytanie": "./pracownia.html#czat",
    "raster/north_raster": "./index.html#tab-north_raster",
    "lab6/notes": "./index.html#tab-notes",
    "planning/shop": "./lab13.html",
}
TEXT = {"hello", "greet", "count", "parity", "spaces"}
DIGITS = "Wagi wytrenowane na zbiorze Optical Recognition of Handwritten Digits (UCI). Źródło i licencja w licenses.txt."
NOTES = {
    "digits/reader": DIGITS,
    "frames/review": DIGITS,
    "digits/adaptive": DIGITS + " Poprawka działa do końca jednego uruchomienia.",
    "adaptive/calibrate": "Czujnik pamięta poprawkę tylko do końca tego uruchomienia.",
    "adaptive/policy": "Nauka działa do końca tego uruchomienia.",
    "adaptive/transfer": "Nauka działa do końca tego uruchomienia.",
    "tuning/read": "AIM wypróbował trzy wielkości sieci i wybrał najlepszą.",
    "text9/context": "To jeden z etapów korekty tekstu. Numery słów pochodzą ze słownika examples/text9/model/lexicon.json.",
    "lab6/notes": "Całe zdania wpiszesz na stronie głównej w zakładce Notatki.",
    "batch/marks": "Całe teksty poprawia program Ogonek z katalogu examples/lab7.",
    "use10/gdzie": 'Cały plik przeszukasz poleceniem: python examples/use10/uzyj.py gdzie examples/use10/regulamin.txt "zwrot towaru"',
    "indicator/indicator": "To pokaz. Nie używaj go w systemach bezpieczeństwa.",
}


def symbols():
    """Plus, minus i razy 5 × 5. Najpierw na środku, potem przesunięte."""
    shapes = [lambda y, x: x == 2 or y == 2, lambda y, x: y == 2, lambda y, x: x == y or x + y == 4]
    pixels = []
    for shift in (1, 3):
        for shape in shapes:
            pixels += [255 if 0 <= y - shift < 5 and 0 <= x - shift < 5 and shape(y - shift, x - shift) else 0
                       for y in range(8) for x in range(8)]
    return pixels


def first_line(name):
    return (EXAMPLES / name).read_text("utf-8-sig").splitlines()[0]


def samples():
    """Dane startowe i wskazówka każdego programu."""
    rows = [list(map(int, line.split(",")[0].split()))
            for line in (EXAMPLES / "recognition/review.test.csv").read_text("utf-8-sig").splitlines()]
    digits, wrong = rows[0], rows[1]
    six = digits[192:256]
    rgb = [230, 32, 55, 30, 60, 220]
    queue = [45, 30, 25, 60, 20, 15] + [0]*18
    lexicon = json.loads((EXAMPLES / "text9/model/lexicon.json").read_text("utf8"))
    ids = {w: i for i, (w, _) in enumerate(lexicon["forms"], 1)}
    context = [ids[w] for w in "wzgórzu rośnie pełen czereśni sąd sad".split()]

    def flags(*on, n=16):
        return [int(i in on) for i in range(n)]

    return {
        "dostawa": ([243, 1], "Masa paczki w gramach, od 1 do 5000. Sprawdź 500 i 501."),
        "hello": ([], "Ten program nie potrzebuje danych. Kliknij „Uruchom”."),
        "greet": (list("Świecie".encode()), "Wpisz imię lub nazwę grupy."),
        "count": (list(b"BANANA"), "Dopisz kilka wielkich liter A."),
        "spaces": (list(b"Ala    ma  kota"), "Dodaj kilka spacji między słowami."),
        "parity": (list(b"10110100"), "Zmień dowolne 0 na 1 albo 1 na 0. Odpowiedź się odwróci."),
        "calc": ([7, 3], "Podaj pary liczb. Na przykład 7 3 daje sumę 10 i różnicę 4."),
        "functions": ([18, 21, 25, 19], "Liczby od 0 do 255, oddzielone spacjami."),
        "sort": ([42, 7, 19, 7, 3], "Od 1 do 8 liczb z zakresu 0–255. Przy dziewiątej program zgłosi błąd."),
        "histogram": ([1, 0, 3, 2, 3, 3], "Liczby od 0 do 3, oddzielone spacjami. Wpisz 4, a program zgłosi błąd, bo tablica ma tylko cztery miejsca."),
        "frames/ratio": ([8, 2, 6, 3, 8, 0], "Pary liczb: dzielna i dzielnik. Zmień ostatnie 0 na 4, a błąd zniknie."),
        "decisions/order": (list(b"001234") + [150, 0] + list(b"001235") + [45, 1],
                            "Zmień pole „Czas (min)”. Numer zapisano jako kody znaków: 48 to 0, a 57 to 9."),
        "hybrid": (rgb + [128]*3, "Każde trzy liczby to jeden kolor RGB. Ostatnia trójka to szary. Zmień ją i szukaj barw, których program nie jest pewny."),
        "color": (rgb + [250, 220, 20], "Każde trzy liczby od 0 do 255 to jeden kolor RGB. Wpisz szary 128 128 128. Ta sieć i tak wybierze kolor, bo nie umie powiedzieć „nie wiem”."),
        "train": (rgb + [250, 220, 20], "Każde trzy liczby to jeden kolor RGB. Wynik: 0 czarny, 1 biały, 2 czerwony, 3 zielony, 4 niebieski, 5 żółty."),
        "indicator/indicator": ([30, 210, 50]*3 + [230, 32, 55] + [30, 210, 50] + [230, 32, 55]*3,
                                "Każde trzy liczby to jeden odczyt koloru. Czwarty odczyt to krótki czerwony błysk. Usuń ostatnie trzy liczby, a zmiana na czerwony zniknie."),
        "modules/reader": (rgb + [128]*3, "Każde trzy liczby to kolor RGB. Znak ? oznacza zbyt niepewną odpowiedź."),
        "lab5/mosaic": ([223, 64, 65, 0, 0, 0] + [1]*24, "Kolor RGB, miejsce X i Y, przejścia oraz 24 koraliki: 1 mam, 0 nie mam. Zmień dziesiątą jedynkę na 0."),
        "batch/palette": ([223, 64, 65, 0, 0, 0, 230, 60, 60, 1, 0, 0, 250, 170, 40, 2, 0, 0,
                           36, 100, 157, 3, 0, 0, 40, 95, 150, 4, 0, 0, 220, 70, 70, 5, 0, 0],
                          "Każde sześć liczb to jedno pole: kolor RGB, miejsce X i Y oraz przejścia od 0 do 2."),
        "digits/reader": (digits[:64] + six + [0]*64, "Każda cyfra to 64 liczby od 0 (tło) do 16 (kreska), wierszami po 8."),
        "digits/adaptive": (six + [255] + six + [6] + six + [255],
                            "Każde pole to 64 piksele i jedna liczba na końcu. 255 znaczy „odczytaj”, a 0–9 znaczy „naucz się, że to ta cyfra”."),
        "frames/review": (digits[:64] + six + [0]*64, "Każdy wiersz to 64 liczby od 0 (tło) do 16 (kreska). Zmień jedną liczbę na 17, a program odrzuci tylko ten obrazek."),
        "recognition/review": (wrong, "Sześć obrazków po 64 liczby od 0 do 16. Druga cyfra to zero z dorysowaną kreską, które model wziął za 9."),
        "symbols/reader": (symbols(), "Każdy znak to 64 liczby, 0 to tło, 255 to kreska. Pierwsze trzy znaki są na środku, następne trzy przesunięte."),
        "symbols/improve": (symbols(), "Te same sześć znaków co w przykładzie „Plus, minus czy razy?”."),
        "pipeline/read": (digits + [45, 0, 9], "Trzy ostatnie liczby to czas w minutach (dwie) i dobór słów. Zmień 45 na 90. Zamień ostatni obrazek na same zera, a program zatrzyma wiadomość."),
        "text9/context": (context + [-1]*6, f'Cztery numery słów z otoczenia, potem słowo oryginalne i możliwe zamiany. {ids["sąd"]} to „sąd”, {ids["sad"]} to „sad”. Puste miejsca mają wartość −1.'),
        "lab6/notes": (flags(3, 10) + flags(6) + flags(0, 1) + flags(14),
                       "Pozycje od 0: znak zapytania, słowo pytające, zadanie, polecenie, obietnica, konieczność, decyzja, wybór, zrobione, przeczenie, dzień, godzina lub data, bezokolicznik, prośba, informacja, odwołane."),
        "batch/marks": ([26, 26, 26, 26, 25, 17, 14, 3, 11, 26, 26, 25, 17, 14, 3, 11, 14, 26,
                         25, 17, 14, 3, 11, 14, 26, 26, 26, 17, 14, 3, 11, 14, 26, 26, 26, 26],
                        "Każdy wiersz ma 9 numerów: 4 litery przed, badana litera i 4 po niej. 0 to a, 25 to z, 26 to brak litery."),
        "generation/notice": (list(b"003124") + [240, 0, 9], "Sześć cyfr numeru jako kody znaków (48 to 0, 57 to 9), czas w minutach w dwóch bajtach i liczba, która zmienia słowa. Zmień ostatnią liczbę z 9 na 2."),
        "roadmap10/pytanie": (sum(([1, 0] + flags(word, n=64) for word in (0, 8, 14, 24)), []),
                              "Jedynka w słowniku oznacza jedno słowo. Pozycje 0–7 to wyjazd, 8–13 powrót, 14–21 nocleg, 22–28 miejsce zbiórki. Ustaw „Obce słowo” na Tak, a model poprosi o wyjaśnienie."),
        "adaptive/calibrate": ([100, 255, 100, 1, 100, 255], "Pary liczb: odczyt i polecenie. 255 pyta o wynik, 1 uczy, że to ruch, 0 uczy, że to spoczynek."),
        "adaptive/policy": ([80, 80, 250], "Podaj odczyty od 0 do 255. Odczyty od 250 program zawsze odrzuca i niczego się z nich nie uczy."),
        "adaptive/transfer": ([60, 100, 100], "Podaj odczyty. Przy 60 nauczyciele nie są dość pewni, więc uczeń się nie zmienia. Przy 100 już tak."),
        "frames/signal": ([20, 60, 110, 150, 200], "Odczyty od 0 do 255. Sprawdź 128 i 129, bo tu model zmienia zdanie."),
        "tuning/read": ([4, 56, 94, 116, 140, 162, 200, 252], "Wpisz odczyty od 0 do 255. Każda cyfra wyniku odpowiada kolejnemu odczytowi: 1 to w normie, 0 to poza normą."),
        "raster/north_raster": ([157, 41], "Pierwsza liczba porusza zorzą, druga zmienia krajobraz. Wpisz 20 zamiast 157."),
        "raster/load_chart": ([220, 100, 170, 2], "Czas A, czas B, termin i kolor cienkiego paska na samym dole: 0 szary, 1 zielony, 2 czerwony. Program go nie wylicza. Zmień 220 na 120 i 2 na 1."),
        "lab10/rysik": (list(map(int, first_line("lab10/rysik.test.csv").split(",")[0].split())),
                        "Obrazek 16 × 16: 0 to tło, 255 to kreska. Na start jest strzałka w prawo. Wygodniej narysujesz w pracowni."),
        "lab3/shoal.frame": ([218, 128, 128, 128, 255, 255, 255, 255, 38, 128, 128, 128, 255, 255, 255, 255,
                              128, 218, 128, 128, 255, 255, 255, 255, 128, 38, 128, 128, 255, 255, 255, 255,
                              218, 128, 128, 128, 177, 128, 255, 255],
                             "Osiem liczb na rybę, parami X i Y: światło, prędkość, meduza, sąsiad. 128 to środek, więcej to w prawo lub w dół, 255 255 to nikogo w pobliżu."),
        "lab8/pairs": ([5]*128, "128 liczb to różnice między zdjęciami: 0 brak różnicy, 63 bardzo duża. Najwygodniej otworzyć pracownię i wybrać zdjęcia."),
        "lab9/gap": ([176, 4, 32, 3, 144, 1, 68, 172, 1, 7], "Pauzy krótsze niż próg program zostawia. Maska 7 znaczy, że skracamy pauzy na początku, w środku i na końcu."),
        "offers/porownaj": ([220, 30, 244, 26, 24, 36, 19, 27, 3, 1], "Kwoty są w groszach. Zmień cenę routera z 795 na 796, a taniej wyjdzie obecna oferta. W surowych bajtach to ósma liczba, 27 na 28."),
        "decisions/delivery-index": ([40, 20, 30, 1, 4, 2, 2],
                                     "Zmień najpóźniejszy termin z 2 na 5 dni. Wygra wtedy tańsza oferta nr 2."),
        "decisions/crate": (list(map(int, first_line("decisions/crate.test.csv").split(",")[0].split())),
                            "Zmień limit masy na 2 kg. Potem podnieś minimum punktów do 300."),
        "roadmap10/zmiana/zmiana": (list(map(int, first_line("roadmap10/zmiana/zmiana.test.csv").split(",")[0].split())),
                                    "Godziny podajesz w minutach od północy. Obok pola widać zwykły zapis."),
        "frames/press": ([100, 0, 100, 5, 100, 7], "Pary: liczba zleceń (0–255) i ryzyko przestojów (0–15)."),
        "planning/shop": ([6] + queue + [120, 0], "Najpierw liczba zleceń, potem 24 czasy w minutach (0 = puste) i termin w dwóch bajtach. Zmień 120 na 90, a program odmówi."),
        "planning/direct": ([6] + queue + [120, 0], "Najpierw liczba zleceń, potem 24 czasy w minutach (0 = puste) i termin w dwóch bajtach. Zmień 120 na 90, a program odmówi."),
        "frames/loads": (queue + [1, 0]*3 + [0]*18, "24 czasy, potem 24 oznaczenia: 1 = drukarka A, 0 = drukarka B. Spróbuj zejść do 100 minut."),
        "pipeline/ticket": (list(b"003124") + [9, 6] + queue + [120, 0], "Zmień termin ze 120 na 90 (przedostatnia liczba), a program odmówi. Zmień 9 na inną liczbę, aby dostać inne słowa."),
    }


def port_info(port):
    tensor = port.type.tensor_type
    return dict(name=port.name, type=onnx.TensorProto.DataType.Name(tensor.elem_type).lower(),
                shape=[d.dim_value if d.HasField("dim_value") else d.dim_param or "?" for d in tensor.shape.dim])


def entry(path, label, sample, raw):
    name = path[:-4]
    title, description, group = label
    values, hint = sample
    model = onnx.load_model_from_string(raw)
    metadata = {p.key: p.value for p in model.metadata_props}
    ports = [port_info(p) for p in model.graph.input]
    for port in ports:
        shared = port["name"] == "shared"
        assert shared or port["name"] == "input"
        port.update(flex=isinstance(port["shape"][0], str), values=[1]*24 if shared else values,
                    utf8=name in TEXT, hint="24 koraliki: 1 mam, 0 nie mam." if shared else hint)
        if name == "text9/context":
            port["paddingFrom"] = 4
            port["maxId"] = len(json.loads((EXAMPLES / "text9/model/lexicon.json").read_text("utf8"))["forms"])
    return dict(id=path, title=title, description=description, group=group, note=NOTES.get(name, ""),
                source=(EXAMPLES / path).read_text("utf-8-sig"), app=APPS.get(name, ""),
                inputs=ports, outputs=[port_info(p) for p in model.graph.output],
                kind=metadata.get("aim.kind", "sequential"), size=len(raw),
                model="examples/program-" + name.replace("/", "--") + ".onnx",
                hash=hashlib.sha256(raw).hexdigest())


def references(item, raw):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
    base = {p["name"]: p["values"] for p in item["inputs"]}
    other = {k: list(v) for k, v in base.items()}
    if not other["input"]:
        other["input"] = [1]
    elif item["inputs"][0]["shape"][0] == "B":
        other["input"] *= 2
        other["input"][-1] = 0 if item["kind"] == "text" else other["input"][-1] ^ 1
    else:
        other["input"][0] ^= 1
    cases = []
    for data in [base, other]:
        feeds = {p["name"]: np.asarray(data[p["name"]], dtype=p["type"]).reshape(
            [x if isinstance(x, int) else -1 for x in p["shape"]]) for p in item["inputs"]}
        outputs = session.run(None, feeds)
        cases.append(dict(data=data, results=[dict(shape=t.shape, type=str(t.dtype),
                           hash=hashlib.sha256(t.tobytes()).hexdigest()) for t in outputs]))
    return cases


def translation(items, words, lang):
    """Opisy katalogu w innym języku. Każdy program musi mieć komplet tekstów."""
    if list(words) != [item["id"] for item in items]:
        raise ValueError(f"Check program list in site/katalog-{lang}.json {set(words) ^ {i['id'] for i in items}}")
    for item in items:
        base = dict(title=item["title"], description=item["description"], hint=item["inputs"][0]["hint"], note=item["note"])
        texts = words[item["id"]]
        if texts.keys() != base.keys() or any(bool(texts[key].strip()) != bool(base[key]) for key in base):
            raise ValueError(f"Check translation of {item['id']} in site/katalog-{lang}.json")
    return words


def main():
    labels = json.loads((ROOT / "site/catalog-labels.json").read_text("utf8"))
    paths = list(iter_examples())
    data = samples()
    for folder in ("use10", "use11", "use13"):
        entries = json.loads((EXAMPLES / folder / "catalog.json").read_text("utf-8-sig"))
        for key, (title, description, group, sample, hint) in entries.items():
            if key in labels or not key.startswith(folder + "/"):
                raise ValueError(f"Incorrect example metadata {key}")
            labels[key] = [title, description, group]
            data[key[:-4]] = sample, hint
    if sorted(labels) != paths or sorted(n + ".aim" for n in data) != paths:
        raise ValueError(f"Check catalogue labels {set(paths) ^ labels.keys()} or inputs "
                         f"{set(paths) ^ {k + '.aim' for k in data}}")
    (STAGE / "examples").mkdir(exist_ok=True, parents=True)
    items, cases = [], {}
    for path in paths:
        try:
            raw = compile_example(path)
            item = entry(path, labels[path], data[path[:-4]], raw)
            cases[path] = references(item, raw)
            (STAGE / item["model"]).write_bytes(raw)
            items.append(item)
        except Exception as exc:
            raise RuntimeError(f"Could not prepare {path}") from exc
    outputs = [(STAGE / "catalog.json", items), (ROOT / "dist/pages-cases.json", cases)]
    for path in sorted((ROOT / "site").glob("katalog-*.json")):
        lang = path.stem.split("-")[1]
        words = translation(items, json.loads(path.read_text("utf8")), lang)
        outputs.append((STAGE / f"catalog.{lang}.json", words))
    for target, obj in outputs:
        target.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n", "utf8", newline="\n")
    print(f"Compiled and ran {len(items)} AIM examples twice.")


if __name__ == "__main__":
    main()
