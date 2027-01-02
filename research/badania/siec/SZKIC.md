# Szkic: duży model opisany kodem w stylu AIM

To próba poza AIM. Nic w AIM się nie zmieniło i dzisiejszy AIM nie przeczyta tych programów.
Pytanie brzmiało: czy da się opisać duży model czytelnym kodem, skoro nie da się wpisać do kodu setek milionów liczb?

**Odpowiedź: tak, dla modeli językowych.** Budowa modelu mieści się w 30-45 wierszach. Liczby zostają w osobnym pliku.

```
net dalej(numery: [token; N]) -> [f32; N, SLOW] {
    let x = w.slowa[numery]
    for p in w.warstwy {
        x = x + uwaga(normuj(x, p.norma1), p.uwaga)
        x = x + mysl(normuj(x, p.norma2), p.myslenie)
    }
    return normuj(x, w.norma) @ transpose(w.slowa)
}
```

## Co sprawdzono

| Program | Model | Liczb w modelu | Wierszy kodu | Zgodność z oryginałem |
|---|---|---|---|---|
| `cyfry.aim` | mała sieć od cyfr | 1510 | 8 | 1797 z 1797 obrazków tak samo |
| `zdania.aim` | MiniLM, sens zdań | 22,6 mln | 42 | 40 losowych ciągów numerów słów, różnica najwyżej 0,0000032 |
| `pisarz.aim` | SmolLM2 135M, pisze tekst | 134,5 mln | 32 | 143 ze 144 miejsc to samo następne słowo |
| `pisarz.aim` z pięcioma innymi liczbami | SmolLM2 360M | 361,8 mln | 32 | zobacz niżej |

Wiersze policzono bez komentarzy i bez bloków `test`.
Wejścia były losowymi numerami słów, a nie zdaniami z prawdziwych tekstów. To sprawdza zgodność liczenia, nie jakość modelu.

**SmolLM2 135M.** Oryginalny plik ma liczby zaokrąglone do 4 i 16 bitów, stąd jedna różnica na 144.
Po usunięciu tych zaokrągleń z oryginału zgadza się 144 na 144, a oceny słów różnią się najwyżej o 0,0006.

**SmolLM2 360M.** Oryginalny plik 8-bitowy wybiera to samo słowo tylko w 62 ze 128 miejsc.
To nie jest błąd kodu. Ten sam oryginalny graf z tymi samymi wagami, ale liczący w pełnej dokładności, zgadza się w 128 na 128 miejsc, różnica ocen 0,00008.
Wskazuje to na zaokrąglanie w trakcie liczenia, które ma wersja 8-bitowa.
Tej próby nie da się jeszcze powtórzyć z plików w tym folderze.

Poza modelami: 2308 losowych programów (11 494 porównania dwóch silników i osobnego, dokładniejszego liczenia) bez różnicy.

## Jak to chroni przed pomyłką

1. Każdy rozmiar jest sprawdzany przed uruchomieniem. Komunikat podaje wiersz.
2. Kod i plik z liczbami muszą się zgadzać co do nazwy i rozmiaru. Nic nie może zostać nieopisane.
3. Każda waga musi wpływać na wynik. To łapie zapomniany składnik albo użycie dwa razy tej samej tablicy.
4. Blok `test` porównuje wynik z liczbami z oryginalnego modelu. Tylko on wykryje na przykład zamianę dwóch tablic tej samej wielkości.

`check` ostrzega, gdy programowi brakuje bloku `test`.

## Kod pisany automatycznie

Trzy programy z tabeli napisano ręcznie. Teraz robi to też narzędzie `z_onnx.py`, które samo pisze taki kod z pliku ONNX.
Co umie i jak je sprawdzono, opisuje [Z-ONNX.md](Z-ONNX.md).

## Czego ten szkic nie umie

- **Obrazu i dźwięku.** Brakuje splotów, więc MobileNet, Silero i słuchająca część Whispera odpadają.
- **Szybkiego pisania tekstu.** Każde nowe słowo liczy całe zdanie od nowa. Brakuje pamięci poprzednich słów, a do niej potrzeba kilku wyników naraz.
- **Kilku zdań naraz.**
- **Małych plików.** Wagi są zapisane w pełnych liczbach 32-bitowych, więc 135M zajmuje 538 MB.
- **Samego tekstu.** Program dostaje i oddaje numery słów. Zamiana tekstu na numery wymaga słownika modelu.

Nie sprawdzono: karty graficznej ani modeli powyżej 0,5 mld liczb.

## Czego potrzebowałby AIM

W kolejności, w jakiej jedno zależy od drugiego:

1. Tablice liczb `f32` z rozmiarami sprawdzanymi przed uruchomieniem, także nieznanymi, jak `N`.
2. `model w: Rekord from "plik.safetensors"`, czyli wagi o dowolnej budowie. Dziś AIM czyta tylko proste klasyfikatory.
3. Działania na całych tablicach: `@`, `softmax`, `mean`, `transpose` i kilkanaście innych.
4. `for p in w.warstwy`.
5. Kontrola nieużytych wag i blok `test` dla sieci.

To duża zmiana: nowy rodzaj programu, a nie kolejna funkcja. Rozjazdy ze składnią AIM do rozstrzygnięcia:
zapis `[f32; A, B]` obok `[[f32; B]; A]`, słowo `net`, które w AIM bywa zwykłą nazwą, oraz układ macierzy `[wejścia, wyjścia]`, odwrotny niż w plikach wag AIM.

## Użycie

```
python siec.py check cyfry.aim
python siec.py test  cyfry.aim
python siec.py build cyfry.aim cyfry.onnx
python proby_siec.py bledy
python proby_brzegi.py
```

Zbudowany plik ONNX ma od 1 do 120 kB, bo korzysta z tego samego pliku z liczbami. Oba muszą leżeć obok siebie.
W folderze są wagi tylko dla cyfr. Wagi dwóch większych modeli robi `przenies.py` z pobranych plików ONNX.
