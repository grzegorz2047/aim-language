# Jak TinyASR opisuje w środku podobne i tak samo brzmiące słowa

Stan na 1 stycznia 2027 r. Oryginalny `model.onnx` (polski, czeski, słowacki) słuchał sztucznej mowy z dwóch głosów. Niczego nie uczono i nie użyto nagrań ludzi.

## Odpowiedzi

**Czy słowo ma w środku wspólny obraz mimo innego głosu? Tak, ale głos z niego nie znika.** To samo słowo powiedziane drugim głosem leży w każdej warstwie bliżej niż słowo różniące się jedną głoską. Zgadza się to w 91–98% porównań, a przypadek dałby 50%. Jednocześnie aż do końca kodera da się rozpoznać, kto mówi.

**Od której warstwy rozchodzą się podobne słowa? Takiej warstwy nie znaleziono.** Pary w rodzaju bak/pak różnią się już w samym dźwięku (93%). Kolejne warstwy ich od siebie nie odsuwają. Robią co innego: **zbliżają do siebie dwa wykonania tego samego słowa**, najmocniej do warstwy 7. Przez to odstęp między „to samo” a „prawie to samo” rośnie z 18% do 34–37%. Według reguły zapisanej przed pomiarem jest trwale większy niż w dźwięku od warstwy 4, ale ten numer zależy od sposobu mierzenia.

**Co rozstrzyga między „kot” a „kod”? Najczęściej przyzwyczajenie modelu, a zdanie wokół tylko je przesuwa.** Dźwięk obu słów był identyczny co do bitu. Sąsiednie słowa zmieniają ocenę pisowni we właściwą stronę. Gdy jednak zdanie wymaga innego słowa niż to, które model pisze domyślnie, poprawny zapis pojawia się tylko w 18 z 82 zdań (wskazówka przed słowem) i w 12 z 82 (wskazówka po słowie). Wiedza o zdaniu dociera przez opis dźwięku z kodera. Wpływ pamięci już napisanego tekstu jest mały i niepewny.

A pytanie, od którego się zaczęło: czy odczyt z wnętrza pokaże, jak model koduje każdy wyraz? **Częściowo.** Widać, które wykonania model uznaje za podobne i jak to się zmienia po drodze. Nie znaleźliśmy natomiast osobnego miejsca na „kot”. Opis słowa to kilka do kilkudziesięciu ramek, w których mieszają się słowo, głos i sąsiednie wyrazy.

## Pojęcia

- **Koder** zamienia dźwięk w ciąg **ramek**, czyli list od 80 do 512 liczb. Jedna ramka opisuje chwilę od 10 do 160 ms. Ma 15 **warstw**, tutaj `w1`–`w15`. Przed nimi są `dźwięk` (głośność 80 pasm tonów) i `sploty` (wstępne przetworzenie), a po nich `wyjście`.
- **Dekoder** pisze tekst kawałkami. Korzysta z `wyjścia` oraz z **pamięci tekstu**, czyli z tego, co już napisał.
- **Trafność** mówi, jak często słowo X z drugiego głosu jest bliżej tego samego słowa niż innego. Przypadek daje 50%.
- **Przewaga** mówi, o ile bliżej: różnica obu odległości podzielona przez ich sumę. Zero to brak różnicy.
- **Odległość** dwóch słów: układamy ich ramki w czasie tak, by najlepiej do siebie pasowały, i uśredniamy kąt między nimi.
- **Przedział** w nawiasie (95%) powstał z 10 000 losowań par słów.

## Warstwa po warstwie

Kolumny 2–8 dotyczą podobnych słów (81 par), ostatnie dwie słów brzmiących tak samo (22 pary). Wszystko w procentach.

| Opis | Trafność | Przewaga | Przewaga przy losowych wagach | To samo słowo, dwa głosy ① | Podobne słowa, ten sam głos ① | Rozpoznany głos ② | Słowo wygrywa z głosem ③ | Kontekst przed: właściwe / obce słowo ④ | Kontekst po: właściwe / obce słowo ④ |
|---|---|---|---|---|---|---|---|---|---|
| dźwięk | 93 | 18 (15–20) | 18 | 43 | 43 | 78 | 33 | 50 / 50 | 50 / 50 |
| sploty | 94 | 8 (7–9) | 13 | 65 | 49 | 96 | 7 | 50 / 50 | 50 / 50 |
| w1 | 98 | 14 (13–15) | 7 | 49 | 45 | 91 | 24 | 52 / 51 | 51 / 46 |
| w2 | 98 | 16 (15–18) | 3 | 44 | 44 | 85 | 34 | 52 / 55 | 47 / 50 |
| w3 | 98 | 19 (17–20) | 1 | 39 | 42 | 86 | 44 | 51 / 53 | 49 / 51 |
| w4 | 98 | 23 (22–24) | 1 | 33 | 38 | 87 | 60 | 50 / 54 | 53 / 48 |
| w5 | 96 | 24 (23–26) | 1 | 31 | 38 | 87 | 57 | 49 / 56 | 50 / 50 |
| w6 | 97 | 29 (27–31) | 1 | 27 | 37 | 84 | 68 | 52 / 53 | 53 / 51 |
| w7 | 97 | 34 (32–36) | 1 | 25 | 39 | 81 | 74 | 53 / 53 | 51 / 49 |
| w8 | 95 | 33 (30–35) | 1 | 30 | 46 | 82 | 69 | 50 / 52 | 52 / 49 |
| w9 | 94 | 35 (32–38) | 0 | 31 | 51 | 82 | 72 | 58 / 58 | 56 / 51 |
| w10 | 91 | 29 (26–32) | 0 | 39 | 56 | 80 | 60 | 68 / 64 | 73 / 63 |
| w11 | 95 | 32 (30–34) | 1 | 28 | 41 | 79 | 67 | 67 / 62 | 65 / 54 |
| w12 | 96 | 34 (31–36) | 1 | 27 | 43 | 78 | 74 | 68 / 61 | 66 / 52 |
| w13 | 96 | 37 (34–39) | 0 | 27 | 46 | 81 | 77 | 70 / 68 | 68 / 56 |
| w14 | 95 | 28 (26–31) | 1 | 33 | 46 | 86 | 58 | 68 / 63 | 66 / 54 |
| w15 | 93 | 29 (26–31) | 1 | 34 | 49 | 83 | 60 | 66 / 64 | 64 / 55 |
| wyjście | 95 | 31 (28–34) | 1 | 32 | 48 | 85 | 65 | 70 / 65 | 66 / 56 |

① Odległość jako procent odległości między słowami zupełnie różnymi. Mniej znaczy bliżej. Dodane po poznaniu wyników.<br>
② Jak często słowo leży bliżej innego słowa w tym samym głosie niż tego innego słowa w drugim głosie. Przypadek to 50%.<br>
③ Co jest bliżej: to samo słowo drugim głosem czy podobne słowo tym samym głosem. Powyżej 50% wygrywa słowo.<br>
④ Jak często opis słowa przypomina bardziej ten z drugiego zdania o tej samej wskazówce niż ten ze zdania o przeciwnej. „Obce” to kontrola dodana po wynikach: w te same zdania wstawiono słowo z zupełnie innej pary.

Pełne liczby z przedziałami są w [`wyniki_a.json`](wyniki_a.json), [`wyniki_b.json`](wyniki_b.json) i [`po_fakcie.json`](po_fakcie.json).

## Podobne słowa

**Co widać w tabeli.** Między dźwiękiem a `w7` odległość tego samego słowa w dwóch głosach spada z 43% do 25%. Odległość podobnych słów w jednym głosie prawie stoi: 43% i 39%. Wyraźnie większa niż w dźwięku jest tylko w `w9` i `w10`. Dlatego „warstwy uczą się pomijać różnicę głosu” pasuje do danych lepiej niż „warstwy rozdzielają podobne słowa”.

**Głos zostaje.** Daje się rozpoznać w 78–96% porównań, na wyjściu w 85%. Zmienia się to, co przeważa. W dźwięku o podobieństwie częściej decyduje głos (słowo wygrywa w 33%), a na wyjściu słowo (65%).

**Przykłady.** Przewaga w dźwięku i w `w7`: bak/pak 25% → 47%, mata/data 6% → 40%, bułka/półka 7% → 43%. Trudne pozostają lampa/rampa (0% → 7%) i kino/kina (8% → 10%, a na wyjściu 4%).

**Początek, środek, koniec.** Różnica na początku i w środku spełnia regułę od `w4`. Różnica na końcu nie spełnia jej w żadnej warstwie. Nie znaczy to, że model gorzej traktuje końcówki. Te pary różnią się mocno już w dźwięku (28%), a głębokie warstwy opisują słowo z opóźnieniem. Gdy okno przesunąć o 160 ms, także tu reguła jest spełniona, od `w11`.

**Jak pewny jest numer 4.** Inne sposoby mierzenia dają zwykle od `w1` do `w6`, a jeden, sprawdzony w przeglądzie, aż `w15`. Gdy słowo stoi wewnątrz płynnego zdania, a głosy są trzy, reguła nie wskazuje żadnej warstwy: trafność wynosi 98% w `w2`–`w5` i spada do 72–77% w `w14`–`wyjściu`. Po przesunięciu okna o 160 ms wraca do 96–99%, więc to głównie skutek opóźnienia.

**Kontrole.**

- Ta sama sieć z losowo przestawionymi wagami ma na wyjściu 1–2% przewagi zamiast 31%. Wzrost przewagi bierze się więc z tego, czego model się nauczył, a nie z samej budowy.
- Przestawione etykiety słów dały 49–53%. To tylko sprawdzian programu.
- Sama długość słowa daje 60%, a sama głośność w czasie 76% (ta druga liczba pochodzi z przeglądu). Tłumaczą część wysokiego wyniku w dźwięku, ale nie jego wzrost w warstwach.
- W ciszy tuż po słowie głębokie warstwy nadal rozróżniają podobne słowa, na wyjściu w 94%. W samym dźwięku jest tam równo 50%. Ślad słowa przesuwa się więc w czasie poza słowo.

## Słowa brzmiące tak samo

Każda z 24 par, np. kot/kod, morze/może, Bóg/buk, dostała po cztery zdania na słowo. W dwóch wskazówka stoi przed słowem, w dwóch po nim. Próbki słowa są wszędzie te same, otoczone ciszą po 240 ms. Główny wynik obejmuje 22 pary, które model rozpoznał w zdaniu bez wskazówki. Zamiast lód/lut pisał w nim „lud”, a zamiast chart/hart „hard”.

| | Wskazówka przed słowem | Wskazówka po słowie |
|---|---:|---:|
| Przesunięcie oceny we właściwą stronę, średnia | 2,29 (1,36–3,33) | 1,31 (0,75–1,92) |
| To samo, mediana | 1,49 | 1,16 |
| – z tego przez opis dźwięku | 2,11 | 1,31 |
| – z tego przez pamięć tekstu | 0,17 (−0,07–0,44) | 0,00 |
| To samo jako zmiana szansy, gdy do wyboru są tylko te dwie pisownie | 17 pkt proc. (7–27) | 9 pkt proc. (5–15) |
| Właściwy zapis | 56% (51–62) | 54% (51–57) |
| Właściwy zapis, gdy zdanie wymaga słowa innego niż domyślne | 18 z 82 | 12 z 82 |

Ocena to logarytm szansy, że model napisze dane słowo. Przesunięcie porównuje zdania pasujące do pierwszego słowa z pasującymi do drugiego. Przesunięcie o 1 zmienia stosunek szans około 2,7 raza, o 2,3 około 10 razy. Kto zawsze pisze tę samą z dwóch wersji, ma 50% właściwych zapisów.

**Przykłady zapisu.**

| Zdanie | Co napisał model |
|---|---|
| kod programu, który napisał informatyk | oba głosy: „to jest **kod** programu”. Słowo rozstrzygnęło się dopiero po wskazówce stojącej za nim |
| kod do domofonu i alarmu | oba głosy: „to jest **kot** do domofonu i alarmu” |
| błędny kod (programista) | jeden głos „błędny kod”, drugi „błędny kot” |
| wzburzone morze / być może | poprawnie, gdy wskazówka jest przed słowem |
| morze ma wysokie fale i słoną wodę | zawsze „**może** ma wysokie fale” |
| buk z grubym pniem i zielonymi liśćmi | zawsze „**Bóg** z grubym pniem”, choć wskazówka zmniejsza przewagę „Boga” |

**Skąd wiadomo, że to opis dźwięku.** Wzięto wyjście kodera z jednego zdania i pamięć tekstu z drugiego, we wszystkich czterech połączeniach. Ocena pisowni szła za wyjściem kodera. Nie rozstrzygnęło jednak samo brzmienie, bo było identyczne: **koder dopisał do ramek słowa to, co usłyszał obok**. To jedyne miejsce w tym badaniu, w którym coś podmieniano, i tylko tu można mówić, że model z informacji korzysta.

**W której warstwie to widać.** Ten sam dźwięk ma inny opis już od `w1`, ale do `w7` różnica jest mała: do 5% tego, co dzieli dwa różne słowa. Wyraźnie rośnie w `w10`, do 37% (przed) i 12% (po). W `w14`–`wyjściu` przy wskazówce przed słowem sięga 85–106%, ale te warstwy opisują wtedy prawdopodobnie jeszcze poprzednie słowo. Według zapisanej reguły od `w10` da się też odczytać, po czyjej stronie jest zdanie (68–73%). **Kontrola dodana po wynikach osłabia ten wniosek:**

- Gdy wskazówka stoi przed słowem, wstawienie obcego słowa daje prawie to samo (61–68%). Warstwy pokazują więc, z jakiego rodzaju zdania pochodzi słowo, a nie które znaczenie wybrano.
- Gdy wskazówka stoi po słowie, własne słowo wypada lepiej od obcego o 12–14 punktów w `w11`–`w14`. Coś związanego z dopasowaniem zdania do słowa może tam być, ale bez poprawki na liczbę sprawdzonych warstw.

**Sens czy gramatyka.** W parach typu morze/może samo zdanie zdradza, czy pasuje rzeczownik, czy czasownik. Wpływ jest tam większy (3,55 i 1,91) niż między dwoma rzeczownikami, jak kot/kod (1,41 i 0,89). Ten podział też powstał po wynikach.

## Ograniczenia

- **Dwa głosy z jednego generatora** (Piper), bez losowej zmienności wymowy. Trzeci, `darkman`, odpadł według reguły zapisanej wcześniej: model dobrze rozumiał jego zdania, ale tylko 33% pojedynczych słów. Wynik nie musi dotyczyć ludzi.
- **Słowo stoi w sztucznej ciszy.** W płynnej mowie obraz jest podobny tylko po uwzględnieniu opóźnienia.
- **Test podobnych słów pokazuje, co da się odczytać**, a nie z czego model korzysta.
- **„Właściwy zapis” ledwo przekracza próg.** Wynik niosą nieliczne pary. Dla wszystkich 24 par jest to 54% (47–61) i 49% (42–55), czyli nierozstrzygnięte.
- **Oceny pojedynczych zdań są kruche.** Dłuższa cisza na końcu pliku zmieniała je przy wskazówce przed słowem średnio o 1,3, raz o 9,2. Średni wpływ prawie się nie ruszył (2,24). Nie należy też porównywać 2,29 z 1,31, bo zdania są inaczej zbudowane.
- **Jeden komputer i jedno ustawienie**: ONNX Runtime na jednym wątku.

## Co było ustalone wcześniej, a co później

[Reguła wyboru głosów](KROK0.md) i [kryteria z przewidywaniami](KRYTERIA.md) trafiły do repozytorium przed wynikami końcowymi i się nie zmieniły. Z historii nie da się tylko sprawdzić, że progu 60% dla testu kot/kod użyto przed próbą, bo zapisano go razem z wynikami roboczymi.

**Krok 0.** Model rozumie tę mowę: w 24 zdaniach pomylił 1,3% słów (`gosia`), 2,7% (`darkman`) i 0,7% (`mc_speech`). Wycinanie wyników pośrednich nie zmieniło tekstu w żadnym z 72 zdań.

**Przewidywania.** Pięć z ośmiu się sprawdziło, między innymi warstwa 2–5 według reguły, rzadka zmiana zapisu i skok różnicy w `w9`–`w11`. Trzy sprawdziły się częściowo. Przewaga wzrosła do `w7` 1,9 raza zamiast co najmniej 2. Głos nie zanikł, ale słowo zaczęło z nim wygrywać już w `w4`, a nie w `w6`–`w8`. Wskazówka przed słowem działała średnio o 2,3 zamiast 1–2.

**Niezależny przegląd** zrobiły przed tym raportem dwa osobne agenty, które miały podważyć wyniki. Liczby się potwierdziły, a zmieniły się wnioski:

- „Podobne słowa rozchodzą się od `w4`” zamieniło się w „wykonania tego samego słowa się zbliżają”.
- „Od `w10` widać znaczenie słowa” zamieniło się w „widać rodzaj zdania”, po kontroli z obcym słowem.
- „Podpowiedź rozstrzyga zapis” zamieniło się w „zwykle wygrywa domyślna pisownia”.
- Usunięto rozstrzygnięcia dla okien przesuniętych w czasie. Porównywały warstwy z dźwiękiem przesuniętym tak samo, więc nic nie znaczyły. Dawały `w2`–`w6`, a po poprawce w ramce z ciszą wychodzi `w5` i `w6`.

Analizy dodane po wynikach liczy osobny skrypt [`po_fakcie.py`](po_fakcie.py).

## Jak powtórzyć

Potrzebny jest Python z `numpy` 2.5.3, `onnx` 1.24.0, `onnxruntime` 1.29.0 i `piper-tts` 1.9.3 oraz pliki ułożone tak:

```text
KATALOG_POBRANYCH/model/model.onnx
KATALOG_POBRANYCH/tok/tokenizer.json
KATALOG_POBRANYCH/glosy/gosia/pl_PL-gosia-medium.onnx  (i .onnx.json, tak samo darkman i mc_speech)
```

```bash
bash research/tinyasr-slowa/powtorz.sh KATALOG_POBRANYCH KATALOG_ROBOCZY
```

Trwa to około 20 minut na czterech rdzeniach i zajmuje 2,2 GB na pliki robocze. Gotowe części są pomijane, więc po przerwaniu wystarczy uruchomić to samo jeszcze raz. Całość powtórzono tak raz od zera, na tym samym komputerze, i wszystkie liczby wyszły takie same.

| Plik | Bajtów | SHA-256 |
|---|---:|---|
| `model.onnx` (float32) | 248 180 629 | `e79dac9ce1c62a4ed5262f4a75d07a78a543000145cbe70855772144c652b85b` |
| `tokenizer.json` | 125 810 | `03e0688d…0d341d` |
| `pl_PL-gosia-medium.onnx` | 63 221 984 | `d322ded1f1daffeab41bbacd43d6f62ac83a4a5d4d63a297aa39f345f506b358` |
| `pl_PL-darkman-medium.onnx` | 63 221 984 | `cf757ee307e3a7c23d5d8f69934deab51683d01c1c6be376d3e13146020f1530` |
| `pl_PL-mc_speech-medium.onnx` | 63 221 984 | `4c926111b26753c1b0804bebc239ab490e9d5a16d1b1f5b6aed291cd884e370a` |

Model i słownik: Hugging Face `onnx-community/TinyASR-ONNX`, rewizja `2d4cedace27b6c08d19066be14c9db8bad00ce1e`, pakiet `pl-cs-sk`. Głosy: `rhasspy/piper-voices`, rewizja `8d2c956a41f53fda9e69322732b123196795ab29`.

**Licencje głosów.** Karty wszystkich trzech podają dla nagrań uczących **CC0**. `gosia` powstała przez douczenie angielskiego głosu, a `darkman` i `mc_speech` niderlandzkiego. Generator `piper-tts` ma licencję GPL-3.0 lub nowszą. W repozytorium nie ma wag ani nagrań.

## Pomysły na dalsze próby

Żadnego nie zaczęto: podmiana wyniku jednej warstwy między dwoma słowami, więcej głosów z innych generatorów, mowa bez przerw wokół słowa.
