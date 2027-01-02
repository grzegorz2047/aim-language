# Wybór narzędzi w AIM: próba

Otwórz [narzedzia.html](narzedzia.html). Program AIM wybiera minutnik, listę zakupów albo datę. Strona pyta o zgodę, uruchamia narzędzie i oddaje wynik programowi.

| Ukryty zestaw | Wersja | Zwykłe prośby dobrze | Pułapki odrzucone | Złe propozycje |
|---|---|---:|---:|---:|
| pierwszy | pierwsza | 88/90 | dwie grupy razem 72/80* | 5 |
| drugi | druga | 62/70 | 63/66 | 3 |
| ostatni | **końcowa** | **74/80** | **76/80** | **4** |

**Poprawka po uwadze Codexa.** Zestaw „ostatni” nie był w całości nowy. Dziewięć zdań, po pominięciu polskich znaków i interpunkcji, było już we wcześniejszych plikach (Codex znalazł pięć zapisanych identycznie). Bez nich wynik to **69/75** zwykłych próśb i **72/76** pułapek. Gdy pominąć też zdania różniące się tylko liczbą: **60/66** i **66/70**. Cztery błędne propozycje pozostają te same.

\* W zestawie pułapek 20 zdań było prawidłowymi prośbami, stąd wspólny wynik.

Każdy zestaw ułożył inny autor, zanim zobaczył program, i użyto go raz. Potem służył do poprawek, więc między wierszami nie wolno liczyć postępu. Autorami były modele, nie ludzie. Tylko datę strona podaje bez pytania. Na ostatnim zestawie żadna pułapka do niej nie dotarła.

**Znane błędy końcowej wersji:** „jak wroce do domu to wlacz minutnik na 20 minut” (warunek bez przecinka), „dodaj mi otuchy”, „dopisz zakonczenie do wypracowania”, „kup bilet na pociag”. Za każdym razem strona pyta o zgodę.

**Zgodność:** 1847 wejść, 0 różnic między WebAssembly, SafeTensors i ONNX na CPU. **Nie sprawdzono:** Firefox, Safari, telefony, czytnik ekranu, słyszalność dźwięku.

Odtworzenie w katalogu `zrodla`: `wzory.py`, `ucz.py --zapisz`, `zbuduj.py`, `strona.py ..` (AIM 13.0, Node).
