# Archiwum badań z przełomu 2026 i 2027 roku

Plany, programy i wyniki prób, które wcześniej leżały tylko na jednym komputerze. To zapis roboczy, a nie część AIM. Stan i kolejne kroki opisuje ROADMAP w gałęzi `main`.

**Najpierw czytaj `WYNIK.md` albo `RAPORT.md`, a potem `PLAN.md`.** Wyniki dotyczą małych modeli i konkretnych prób. Kilka z nich skończyło się odpowiedzią „nie” albo „nierozstrzygnięte” i tak są opisane.

| Katalog | Co zawiera | Stan |
|---|---|---|
| `zagadka` do `zagadka-5` | czemu początek tekstu psuje kopiowanie w SmolLM2-135M: pięć prób | skończone |
| `zagadka-5/uwaga` | czy inne zmiany ruszają uwagę tak jak znaczniki, z zapisanych liczb | skończone, brak prostego wniosku |
| `zagadka-6` | czy szkoda idzie przez to, gdzie patrzą głowice | **tylko plan**, bez programu i biegu |
| `funkcje` | podejścia do szukania funkcji głowic i liczby, na których się opierają | skończone |
| `zapas` | szukanie głowic zapasowych | skończone, wybór początków szukania do poprawy; surowe wartości próby w `zapas/surowe` |
| `obwod` | droga sygnału 15 → 16 → 17: specyfikacja, protokoły, wynik | skończone, odpowiedź „nie” |
| `detektor` | szukanie porządku w wagach | skończone, pełna lista znalezisk tylko lokalnie |
| `simplify` | skracanie małej sieci do tego samego wyniku co do bitu | prototyp |
| `uszkodzenia` | czy ochrona czterech głowic ratuje kopiowanie | skończone, nie ratuje |
| `przepasc` | szukanie najmniejszej naprawy INT3 | kod i testy, bez pomiaru |
| `pointer` | podpowiadanie powtórzeń | kod i szacunek, wynik daleko pod progiem |
| `male-modele` | rozpoznawanie bloków w grafach, trzy rundy | runda 3 nie przeszła |
| `ffn-slepa` | ślepy test wykrywania reguł FFN | pierwszy zestaw 15/15, drugi nie powstał |
| `puzzle-ocena` | niezależny program oceny rundy Puzzle | gotowy, próba nie ruszyła |
| `m4`, `m4-e14`, `m4-e5` | spakowane wagi 4-bitowe: bity, pamięć, czas | bity i pamięć przeszły, czas nierozstrzygnięty |
| `wielowej` | kilka wejść i wyjść w `net` | wyjścia są w AIM, wejścia to plan |
| `braki` | czego brakuje w AIM, żeby przyjmować więcej sieci | plan |
| `mala-siec` | zlecenie planu małej sieci uczonej od zera | plan, bez uczenia |
| `pr34` | 53 uwagi do PR 34 z dowodami | do poprawienia w PR 34 |
| `tinyasr-slowa`, `wstrzykiwanie`, `lazy` | krótkie skrypty sprawdzające | skończone |

**Starsze prototypy i plany z grudnia 2026.** Zachowane, żeby nie zaczynać od zera. Nie są częścią AIM.

| Katalog | Co zawiera | Stan |
|---|---|---|
| `siec`, `onnx-kod` | zapis modelu jako kodu w stylu AIM i zamiana małej sieci ONNX na kod | podobną drogę mają dziś `aim convert` i `net` |
| `narzedzia`, `akcje` | wybór narzędzia ze zdania i działania w składni AIM | szersza wersja `action` odłożona decyzją właściciela |
| `node` | modele z `aim build` uruchomione w zwykłym JavaScripcie | próba |
| `samokompilator` | mały kompilator AIM zapisany jako wagi | próba |
| `zmiesci`, `limit`, `polaczenie` | modele większe niż pamięć: kompresja, doczytywanie z dysku, połączenie obu dróg | zarysy i plany, `limit` odłożony |

## Co warto wiedzieć przed uruchomieniem
- Programy zagadek 1–5 potrzebują debuggera z gałęzi `claude/network-debugger`, commit `6f23b2c`.
- Próby na modelu wymagają osobnej decyzji właściciela projektu. Zamrożonych prób nie powtarzamy.
- Surowe zapisy prób 2–5 są za duże na ten katalog. Mają osobną gałąź `claude/zagadki-surowe`.
- Ścieżki z prywatnego komputera zamieniłem na `<dom>`, `<brudnopis>` i `<projekt>`, a imię na „właściciel”. W 34 plikach zmieniło to sumę kontrolną. `SUMY.tsv` podaje sumę oryginału i sumę opublikowaną. Dlatego w tych plikach sumy z `ZAMROZENIE.txt` pasują do kolumny z oryginałem. Skrypty z takimi znacznikami wymagają wpisania własnych ścieżek.
- Pominąłem dane losowych sieci z `ffn-slepa`, tabele `.npz` z `uszkodzenia` oraz duże listy z `detektor`. Zestaw `ffn-slepa` da się odtworzyć jego generatorem.
