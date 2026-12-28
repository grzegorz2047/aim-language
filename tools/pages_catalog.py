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
from tools.pages_compile import EXAMPLES, READERS, compile_example, iter_examples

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
    "raster/north_raster": "./index.html#pracownia",
}
TEXT = {"greet": "Świecie", "count": "AIM AAA", "parity": "1011", "spaces": "Ala    ma  kota"}
NOTES = {
    "hello": "Ten program zwraca stały tekst. Zmiana danych nie wpływa na wynik.",
    "quality/evaluate": "W źródle wpisano na stałe RGB (230, 32, 55). Inne kolory sprawdzisz w train.aim.",
    "symbols/improve": "Po treningu uruchamiamy symbols/reader.aim z nowymi wagami symboli.",
    "tuning/signal": "Do deklaracji treningu dołączamy pętlę odczytującą klasę każdego pomiaru.",
    "tuning/read": "Czytnik używa wag wybranych spośród konfiguracji z 0, 4 i 8 neuronami ukrytymi.",
    "text9/context": "Uruchamiasz sieć kontekstową, jeden z etapów korekty tekstu. Dane to identyfikatory słów ze słownika w examples/text9/model/lexicon.json.",
    "lab2/fields": "Używamy gotowych wag z fields.batch4.onnx i czytamy pola po kolei.",
}
HINTS = {
    "adaptive/policy": "Wpisz dwukrotnie tę samą wartość. Porównaj wzorzec z lokalną oceną przed i po nauce.",
    "adaptive/transfer": "Trzy cyfry oznaczają ocenę ucznia, wzorca i ucznia po ewentualnej korekcie.",
    "arithmetic/byte_ops": "Pierwsza liczba to dzielna, druga to dzielnik. Spróbuj 27 5 oraz 27 0.",
    "batch/marks": "9 numerów liter. 0–25 oznacza a–z, a 26 to granica wyrazu.",
    "decisions/crate": "Zmień dwa pierwsze limity (kg, litry). Po progu punktów są masy, objętości i wartości.",
    "decisions/short": "Najpierw dwie maski proponowanych zestawów, potem limity masy i objętości.",
    "decisions/order": "Sześć cyfr ASCII i czas w minutach. 45 1 oznacza 45 + 256 = 301 minut.",
    "frames/ratio": "Dopisz parę 8 0 i porównaj statusy obu wierszy.",
    "histogram": "Spróbuj wpisać 1 1 1 2. Kolejne wyniki liczą zera, jedynki, dwójki i trójki.",
    "lab4/north": "Podaj X, Y, fazę i ziarno. Pełny obraz znajdziesz w raster/north_raster.aim.",
    "lab6/notes": "Flagi 0 lub 1. Na stronie głównej w zakładce Notatki możesz wprowadzać całe zdania.",
    "lab7/marks": "Dziewięć grup po 27 flag określa litery a–z lub granicę wyrazu.",
    "lab8/pairs": "Dwie siatki 8 × 8 różnic między miniaturami. W pracowni możesz wybrać własne zdjęcia.",
    "lab9/gap": "Długość, próg i pozostała pauza w ms, częstotliwość w Hz, pozycja i maska. W pracowni otworzysz WAV.",
    "pipeline/copy": "Pierwsza para podaje liczbę bajtów do wypisania. Zmień 2 na 1.",
    "pipeline/scale": "Cztery liczby po dwa bajty. Zmień czas jednej z drukarek albo termin.",
    "pipeline/read": "Sześć cyfr po 64 piksele, następnie minuty (dwa bajty) i ziarno.",
    "roadmap/crate": "Limity masy i objętości, trzy grupy cech oraz osiem flag wyboru produktów.",
    "roadmap/dispatch": "Werdykt, liczba zleceń i cztery czasy w minutach po dwa bajty.",
    "calc": "Podaj pary liczb. Na przykład 7 3 daje sumę 10 i różnicę 4.",
    "adaptive/calibrate": "Kolejne pary to pomiar i kod. 255 pyta o klasę, 0 lub 1 uczy w tym przebiegu.",
    "frames/loads": "24 czasy w minutach, potem 24 oznaczenia drukarki (1 dla A, 0 dla B).",
    "generation/notice": "Sześć cyfr ASCII, minuty w dwóch bajtach (młodszy pierwszy) i ziarno.",
    "batch/palette": "RGB, pozycja X i Y oraz poziom. Druga tablica określa dostępność 24 kolorów.",
    "raster/load_chart": "Praca A, praca B, termin, ocena (0, 1 lub 2).",
    "raster/north_raster": "Zmień pierwszą liczbę, by przesunąć zorzę, a drugą, by zmienić krajobraz.",
    "roadmap10/zmiana/zmiana": "Ostatnia liczba oznacza przerwę. Zmień 1 na 0 lub 2 i porównaj wynik.",
    "roadmap10/pytanie": "Temat, flaga obcego słowa i 64 pozycje słownika. W pracowni możesz pisać zdaniami.",
}
DIGIT = "64 piksele wierszami po 8, wartości od 0 do 16."


def first_line(relative):
    with (EXAMPLES / relative).open(encoding="utf-8-sig") as file:
        return file.readline().strip()


def samples():
    data = {n: [int(x) for x in first_line(n + ".test.csv").split(",")[0].split()]
            for n in ("decisions/crate", "decisions/order", "frames/ratio", "lab4/north",
                      "lab5/mosaic", "lab7/marks", "lab8/pairs", "lab9/gap", "pipeline/ticket",
                      "recognition/review", "roadmap10/zmiana/zmiana")}
    digits, ticket = data["recognition/review"], data["pipeline/ticket"]
    data.update({k: list(v.encode()) for k, v in TEXT.items()})
    data.update({
        "adaptive/calibrate": [30, 255, 90, 255], "adaptive/policy": [80, 80],
        "adaptive/transfer": [27, 5], "arithmetic/byte_ops": [27, 5],
        "batch/marks": list(range(1, 10)), "batch/palette": [21, 33, 57, 0, 0, 0],
        "calc": [7, 3], "decisions/short": list(map(int, first_line("decisions/short.csv").split(","))),
        "digits/adaptive": digits[:64] + [255], "frames/loads": [5, 4, 3] + [0]*21 + [1] + [0]*23,
        "generation/notice": [48, 48, 51, 49, 50, 52, 240, 0, 9], "hello": [],
        "histogram": [0, 1, 3, 3, 3, 2], "lab5/ascii": data["lab5/mosaic"],
        "lab6/notes": [0, 0, 1] + [0]*13, "pipeline/copy": [2, 0, 65, 66],
        "pipeline/letter": [2], "pipeline/named": ticket, "pipeline/read": digits + [45, 0, 9],
        "pipeline/scale": [4, 0, 5, 0, 5, 0, 6, 0], "pipeline/variable": [2],
        "raster/load_chart": [220, 100, 170, 2], "raster/north_raster": [157, 41],
        "recognition/number": digits, "roadmap/crate": [4, 3] + data["decisions/crate"][4:] + [0, 1, 1] + [0]*5,
        "roadmap/dispatch": [1, 3, 4, 0, 5, 0, 5, 0, 6, 0],
        "roadmap10/pytanie": [1, 0, 1] + [0]*63,
    })
    lexicon = json.loads((EXAMPLES / "text9/model/lexicon.json").read_text("utf8"))
    ids = {w: i for i, (w, _) in enumerate(lexicon["forms"], 1)}
    data["text9/context"] = [ids[w] for w in "wzgórzu rośnie pełen czereśni sad sąd".split()] + [-1]*6
    HINTS["text9/context"] = (f'Cztery słowa kontekstu, potem do ośmiu wariantów. {ids["sad"]} to „sad”, '
                              f'{ids["sąd"]} to „sąd”. Uzupełnij wolne miejsca wartością −1.')
    for names, values, hint in [
        ("digits/reader frames/digits frames/review lab2/fields", digits[:64], DIGIT),
        ("digits/adaptive", data["digits/adaptive"], DIGIT + " Na końcu 255 pyta o cyfrę, 0–9 uczy."),
        ("color hybrid train indicator/indicator modules/decision modules/frame modules/reader quality/replace",
         [230, 32, 55], "Kolejne trójki to czerwony, zielony i niebieski (RGB)."),
        ("frames/press lab/press", [100, 5], "Liczba zleceń i poziom ryzyka od 0 do 15."),
        ("frames/signal tuning/read tuning/signal", [80], "Jeden bajt na pomiar."),
        ("functions sort large/sort32", [7, 2, 8, 1, 6], "Wpisz liczby oddzielone spacjami."),
        ("lab3/shoal lab3/shoal.frame", [128]*8, "Osiem składowych ruchu."),
        ("planning/direct planning/fast planning/fit planning/rules planning/shop planning/starter", ticket[7:],
         "Liczba zleceń, 24 czasy w minutach i dwubajtowy termin (młodszy bajt pierwszy)."),
        ("quality/evaluate", [], "Kolor jest wpisany w kodzie."),
        ("symbols/reader symbols/decision symbols/improve",
         [255 if x in (3, 4) or y in (3, 4) else 0 for y in range(8) for x in range(8)],
         "Znak w siatce 8 × 8. Zero to tło, 255 to kreska."),
    ]:
        for name in names.split():
            data[name], HINTS[name] = values, hint
    for pair, hint in [
        ("lab5/ascii lab5/mosaic", "RGB, X, Y, tryb 0–2 i 24 flagi dostępności kolorów."),
        ("pipeline/ticket pipeline/named", "Sześć cyfr ASCII, ziarno, liczba zleceń, 24 czasy i dwubajtowy termin w minutach."),
        ("recognition/number recognition/review", "Sześć pól 8 × 8. Liczby 0–16 określają intensywność pikseli."),
        ("pipeline/letter pipeline/variable", "Spróbuj 1 dla A lub 2 dla ł."),
    ]:
        for name in pair.split():
            HINTS[name] = hint
    data["indicator/indicator"] *= 3
    HINTS["indicator/indicator"] = "Stan pojawia się po trzech zgodnych odczytach RGB."
    return data


def port_info(port):
    tensor = port.type.tensor_type
    return dict(name=port.name, type=onnx.TensorProto.DataType.Name(tensor.elem_type).lower(),
                shape=[d.dim_value if d.HasField("dim_value") else d.dim_param or "?" for d in tensor.shape.dim])


def entry(path, labels, samples, raw):
    name = path[:-4]
    title, description, group = labels
    model = onnx.load_model_from_string(raw)
    metadata = {p.key: p.value for p in model.metadata_props}
    ports = [port_info(p) for p in model.graph.input]
    for port in ports:
        shared = port["name"] == "shared"
        assert shared or port["name"] == "input"
        port.update(flex=isinstance(port["shape"][0], str), values=[1]*24 if shared else samples[name],
                    utf8=name in TEXT, hint="1 włącza dany kolor, 0 go wyłącza." if shared else HINTS.get(name, ""))
        if name == "text9/context":
            port["paddingFrom"] = 4
            port["maxId"] = len(json.loads((EXAMPLES / "text9/model/lexicon.json").read_text("utf8"))["forms"])
    note = NOTES.get(name, "")
    if name == "large/sort32":
        note = "Przy 32 liczbach w odwrotnej kolejności obliczenia mogą potrwać kilka sekund."
    if path in READERS:
        note = f"To moduł. Uruchamiasz program {READERS[path]}, który z niego korzysta."
    if name.startswith("digits/"):
        note = "Wagi wytrenowane na zbiorze Optical Recognition of Handwritten Digits (UCI). Źródło i licencja w licenses.txt."
    if name.startswith("adaptive/") or name == "digits/adaptive":
        note = (note + " Korekty działają w obrębie jednego uruchomienia.").strip()
    return dict(id=path, title=title, description=description, group=group, note=note,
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
            data[key[:-4]], HINTS[key[:-4]] = sample, hint
    data["lab10/rysik"] = list(map(int, first_line("lab10/rysik.test.csv").split(",")[0].split()))
    HINTS["lab10/rysik"] = "16 × 16 pikseli, od 0 dla tła do 255 dla tuszu. Otwórz pracownię i naszkicuj kształt."
    data["offers/porownaj"] = [220,30,244,26,24,36,19,27,3,1]
    HINTS["offers/porownaj"] = "Kwoty w groszach. 795 gr za router miesięcznie. Zmień 27 na 28, aby przekroczyć próg. Pracownia obsługuje niewiadome."
    if sorted(labels) != paths or sorted(n + ".aim" for n in data) != paths:
        raise ValueError(f"Check catalogue labels {set(paths) ^ labels.keys()} or inputs "
                         f"{set(paths) ^ {k + '.aim' for k in data}}")
    (STAGE / "examples").mkdir(exist_ok=True, parents=True)
    items, cases = [], {}
    for path in paths:
        try:
            raw = compile_example(path)
            item = entry(path, labels[path], data, raw)
            cases[path] = references(item, raw)
            (STAGE / item["model"]).write_bytes(raw)
            items.append(item)
        except Exception as exc:
            raise RuntimeError(f"Could not prepare {path}") from exc
    for target, obj in [(STAGE / "catalog.json", items), (ROOT / "dist/pages-cases.json", cases)]:
        target.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n", "utf8", newline="\n")
    print(f"Compiled and ran {len(items)} AIM examples twice.")


if __name__ == "__main__":
    main()
