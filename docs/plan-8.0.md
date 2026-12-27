# Plan historyczny AIM 8.0 • Jeden program na komputerze i w przeglądarce

[Wypróbuj AIM 7.0](https://grzegorz2047.pl/aim-language/) · [Plan 9.0](plan-9.0.md) · [Testy zadań pilotażowych](../tests/test_roadmap_89.py)

**Cel użytkownika** — otwórz Pracownię mozaiki w przeglądarce, zapisz ją do pracy bez sieci, wróć po zamknięciu karty. Wybierz zdjęcie, rozmiar i posiadane kolory. Otrzymasz wzór, liczbę potrzebnych koralików, brakujące materiały i arkusze do druku. Przenieś projekt do [wersji komputerowej](laboratorium-5.md) i z powrotem bez utraty ręcznych poprawek. Po przygotowaniu aplikacji użytkownik nie potrzebuje terminala.

**Cel autora programu** — opisz wejście, parametry wspólne i wyniki w `.aim`. Kompilator zbuduje pojedynczy ONNX oraz model SafeTensors dla wykonawcy AIM. Widoki na WWW i pulpicie posłużą się tym samym opisem. Model wyliczy indeksy i liczbę materiałów. Za wczytanie zdjęcia, wybór pliku i druk odpowiada aplikacja. Rozróżniamy przenośność modelu i przenośność całej aplikacji.

Etapy zrealizowano w [AIM 8.0](aim-8.0.md). Poniższe obserwacje i szkice pochodzą z okresu przygotowań na [7.0](aim-7.0.md). Antigravity zaproponował pracę offline po ponownym otwarciu, wspólny opis zasobów i obliczenia poza wątkiem interfejsu. Claude wskazał potrzebę jednej definicji przetwarzania tekstu i testów niezależnych od zgodności dwóch wykonawców. Lab 05 i 07 dostarczyły przykładów, w których reprezentacja wejścia dominuje nad danymi.

## Co da się sprawdzić już teraz

### Ta sama karta i mozaika na trzech wykonawcach

[Próba](../examples/roadmap/porty.py) uruchamia modele z 7.0 w SafeTensors i ONNX Runtime. [Skrypt Chromium](../examples/roadmap/porty.mjs) wykonuje te same modele przez ONNX Runtime Web w WebAssembly. Webowy test używa lokalnego serwera. Nie dodaje tych aplikacji do publicznego menu. Porównujemy typ, kształt i skrót wszystkich bajtów każdego portu, w tym obrazu, statusu i wskazania miejsca odmowy.

| Próba na wersji 7.0 | Obserwacja | Konsekwencja |
|---|---|---|
| Karta, 6 rekordów × 7 portów | 42/42 zgodne, także pustka, zły numer, przekroczony termin i skrajne czasy | Można przenieść gotowy model. Trzeba jeszcze sprawdzić prezentację i druk. |
| Mozaika, 3 partie × 3 porty | 9/9 zgodne. Jedna partia ma 2352 pola, inna zawiera nieprawidłową maskę. | Sprawdzamy wybór koloru dla tych samych pól RGB. Różne dekodery fotografii mogą tworzyć różne pola. |
| Notatki, 8 celowo trudnych wejść | Dwie różnice we wskazaniu czasu dla `Spotkanie 9:15Ł` oraz `Sala Ł12:30`. Python uznaje polską literę za część słowa, a użyta w JS granica słowa działa inaczej. | Testuj całe wejście tekstowe przed wyliczeniem 16 flag. Z tej próby nie szacujemy częstości pomyłek. |
| Wyłączenie sieci i odświeżenie | Otwarta karta działała po odłączeniu sieci. Po odświeżeniu nie stała się gotowa. | Przewidzieć jawne pobranie pełnej wersji offline i sprawdzanie gotowości. |

Po [instalacji AIM](cli.md) i [zależności witryny](publikacja.md) powtórz próbę z katalogu projektu. Ostatnie polecenie sprawdza również małe przypadki [planu 9.0](plan-9.0.md), bez zewnętrznego korpusu. Wymaga Pythona, ale nie Node ani przeglądarki.

```sh
cd site
npm ci --ignore-scripts
npm run build
npx playwright install chromium
cd ..
python examples/roadmap/porty.py
python -m unittest tests.test_roadmap_89
```

Pierwszy skrypt przerywa pracę przy różnicy portów. Wynik porównania tekstu i odświeżenia jest diagnostyczny. Docelowo każda niezgodność tekstu w deklarowanym profilu i brak gotowości offline po poprawnym pobraniu będą blokować wydanie.

### Ile kosztuje sposób zapisu danych

- Lab 05 powtarza maskę 24 kolorów w każdym 30-bajtowym rekordzie. Wzór 56 × 42 zajmuje 70 560 bajtów wejścia. Po wydzieleniu samej maski to 14 112 + 24 = 14 136 bajtów. Liczymy wyłącznie zawartość tensorów. Koszt kompilacji, pamięć roboczą i czas trzeba zmierzyć osobno.
- W [Ogonku](laboratorium-7-indeksy.md) słowo opisują okna po 9 symboli. Każdy symbol zajmuje 27 bajtów, bo jedynka wskazuje literę. Indeks skraca okno z 243 do 9 bajtów. W próbie 2048 okien wersja z mnożeniem na liczbach całkowitych zajęła 536,3 µs, a kompaktowy model z dziewięcioma odczytami 759,7 µs. **Węższe wejście nie gwarantuje szybszego wykonania.**

## Co przyspieszyć przed zmianą arytmetyki

W [skrzyni](../examples/decisions/crate.aim) na B zamówień przypada K masek. Dziś powtarzamy cały rekord dla każdej maski. Propozycja Claude’a dla 7.3 rozróżnia dane zamówienia [B,1], dane maski [1,K] i wynik pary [B,K]. Elementy zależne wyłącznie od rekordu obliczamy raz na rekord. Takie samo rozróżnienie przyda się dla jednej maski kolorów wspólnej dla całej mozaiki.

W pomiarze prototypu Claude’a na jednym wątku przy 256 rekordach mediana spadła z 39–41 ms do 5,9–6,5 ms. W 30 720 porównaniach ze starymi modelami nie odnotował różnic. Traktujemy to jako wynik recenzenta do powtórzenia przed wdrożeniem. Prototyp obejmuje część operacji w ONNX. Do przetestowania pozostają m.in. wycinki, redukcje, krótkie listy, ranking i SafeTensors. Zmiana grafu zmieni skrót pliku. Zapisany stan łączymy tylko z odpowiadającą mu wersją modelu. Powtarzalność kompilacji sprawdzamy w obrębie jednej wersji narzędzi.

## Jak zmieniłby się kod

Dziś w [karcie](../examples/pipeline/ticket.aim) trzeba pamiętać, że `schedule[4]` zawiera czas zakończenia i że `schedule[0] == 1` oznacza dokładny wynik. W innym rodzaju decyzji jedynka ma inne znaczenie. Proponujemy nazwy pól i wariantów sprawdzane przez kompilator. Poniższe dwa fragmenty to szkice języka, jeszcze niedostępne w 7.0.

```text
match schedule.verdict {
    OPTIMAL    => confirm(number, schedule.finish, seed)
    UNKNOWN    => review("Uruchom dokładne planowanie")
    INFEASIBLE => refuse("Zmień termin")
}
```

```text
record Pixel { rgb: [u8; 3], x: u8, y: u8, mode: u8 }
context Palette { available: [u8; 24] }
batch pixels: Pixel[1..19200] using palette: Palette {
    let ids = map(pixels, p => swatch(p.rgb, p.x, p.y, p.mode, palette.available))
    return ids, histogram(ids, bins=24)
}
```

Rozmiar partii i indeksy mają jawny zakres. Dla wzoru o 19 200 polach kompilator ma wyznaczyć pamięć przed wykonaniem. Po ręcznej zmianie koloru licznik należy przeliczyć na ostatecznej mapie. Odrzucone pole nie może powiększyć liczby koralików. Gdy brakuje wszystkich kolorów, aplikacja poprosi o jeden dostępny materiał.

## Etapy i warunki przejścia

Każdy wiersz to oddzielny przegląd. Zmiana trafia do kolejnego etapu z wykonywalnym przykładem, testem pozytywnym i negatywnym oraz instrukcją po polsku, w tym poradą po błędzie.

| Etap | Co dostanie użytkownik | Co sprawdzamy przed zamknięciem |
|---|---|---|
| 7.0.1 | Poprawki po przeglądzie Claude’a, przewodnik po zmianach i bezpiecznym wznawianiu | Własna funkcja `bit` nie może po cichu wywoływać funkcji wbudowanej. Błędne metadane, zmieniony zakres przeglądu i uszkodzone pola decyzji mają zatrzymać wykonanie przed OPTIMAL. Wspólne przykłady granic wyrazu przy godzinie w Pythonie i JS. Porównanie z niezależnym wynikiem, próg i remis czytnika, zgodność kontraktu klas ONNX i SafeTensors, niedozwolona nazwa stanu przed wypisaniem odpowiedzi, niepełna końcówka strumienia. |
| 7.1 | Nazwane porty, typy werdyktów i jawne rozgałęzienia | Migracja karty bez ręcznych numerów pól, oddzielne typy `plan` i `decide`, brak gałęzi powoduje błąd kompilacji. UNKNOWN i INFEASIBLE nie potwierdzają zamówienia. |
| 7.2 | Dane o zmiennej długości do zadanej granicy, pozycje w oryginalnym wejściu | Przekazanie długości do następnego bloku, pustka, dokładna granica, przekroczenie, wielobajtowy UTF-8. Wypełnienie poza długością pozostaje niewidoczne. |
| 7.3 | Wspólne parametry partii, indeksy z zakresem, jawne rozwijanie tablic w argumentach | Wnioskowanie, co liczyć raz na partię, rekord i kandydata. Maska mozaiki przekazana raz. W skrzyni osobne wymiary partii i kandydatów. Wyniki jak dla rozwiniętej partii, również po podziale i zmianie kolejności. Ogonek odrzuca symbol 27. Bez cichego zawijania indeksów. |
| 7.4 | Operacje na ograniczonej kolekcji, w tym mapowanie, histogram i stabilne wybieranie pierwszych K | Zestawienie materiałów zgadza się z liczbą zatwierdzonych pól. Po zmianie jednego pola zmieniają się dwa liczniki. Remisy, zera, limit pamięci i licznik większy niż 255. |
| 7.5 | Powtarzalny pakiet danych do oceny, wersje wag i niezależne przykłady kontrolne | Skróty modelu, źródła, słowników i danych, sposób przygotowania, ziarno oraz oczekiwane odpowiedzi ustalone ręcznie. Sprawdź zmianę wersji, brak danych oraz błąd wspólny dla obu wykonawców. |
| 7.6 | Raport kosztu modelu i opcjonalne obliczenia całkowite | Pomiar po optymalizacji osi w 7.3. Sprawdzenie zakresu każdej sumy, zgodność decyzji także przy remisie i braku precyzji. Pomiar przygotowania, pamięci, p50 i p95 na co najmniej dwóch rozmiarach partii. Brak dowodu lub przyspieszenia zostawia dotychczasową ścieżkę. |
| 7.7 | Proponowane `aim bundle`, opis portów i zasobów oraz inspektor lokalnego modelu | Uruchomienie w czystym środowisku, sprawdzenie plików i wersji. Brak zasobu, błędny kształt i niewłaściwy typ blokują start. Przegląd metadanych bez automatycznego uruchamiania upuszczonego pliku. |
| 7.8 | Pracownia WWW z obliczeniami w tle, postępem, anulowaniem i opcją „Pobierz offline” | Test po odłączeniu sieci, odświeżeniu i ponownym otwarciu. Wstępny budżet pełnego zestawu offline to 25 MiB przed kompresją, bez projektów użytkownika. Symulacja utraty sieci i braku miejsca przy uaktualnianiu ma zachować ostatnią działającą wersję. Aktywny manifest zmieniamy dopiero po weryfikacji wszystkich zasobów. Test 1000 wywołań sprawdza zwalnianie tensorów. Mierzymy blokady interfejsu powyżej 50 ms podczas liczenia. |
| 7.9 | Mozaika z listą zakupów i wydrukiem jako jedna pełna aplikacja WWW | Wymiana `.mozaika` w obu kierunkach z ręcznymi poprawkami, na zapisanych polach RGB bez ponownego dekodowania zdjęcia. Te same dane i ostrzeżenia na stronie i komputerze. Wydruk A4, obsługa klawiaturą i ekran 320 px. Zdjęcia i notatki pozostają na urządzeniu. |
| 8.0 | Wydanie, migracja, paczka do pracy offline oraz komplet przykładów | Regresja 5.0–7.0, Windows i Linux, Chromium i drugi silnik. Zero rozbieżności portów dla modeli objętych gwarancją, test pierwszej instalacji i odzyskania po usunięciu danych strony. |

## Ograniczenia i decyzje

- Pełna mozaika jest przykładem odbiorowym aplikacji. Jeśli druk lub widok potrzebuje więcej czasu, wydanie kompilatora oceniamy na podstawie wyników modelu, wymiany projektu i testów pakietu. Publikację aplikacji oznaczamy wtedy oddzielnie. Karta i notatki pozostają próbami przenośności. Nie planujemy trzech pełnych edytorów w 8.0.

- **Na razie w 7.0** unikaj nazywania własnej funkcji `bit`. Na przykład funkcja `bit(x, i)` obliczająca `x / 128` w warunku `bit(m, 0) == 1` daje dziś po minimalizacji 1 zamiast 128. Oba wykonania zwracają ten sam błędny wynik. Zmień nazwę funkcji, np. na `highbit`, i sprawdź wynik. Przy wznowieniu upewnij się, że plik stanu został zapisany. Dla ważnej decyzji sprawdzaj oczekiwany wynik także znanym przypadkiem `aim test`. Dwa identyczne wyniki `verify` mogą pochodzić z tego samego błędu kompilacji.
- Profil tekstowy i pełne notatki przenosimy do 8.1 i kolejnych etapów planu 9.0. Najpierw zbadamy graf pobierający surowe bajty. Jeśli koszt jest zbyt duży, kompilator może wygenerować wspólny moduł przygotowania tekstu dołączony do paczki. W takim przypadku interfejs samego ONNX nadal zaczyna się od cech. W instrukcji i inspektorze rozróżnimy oba przypadki.
- Porównujemy bajty i statusy modeli na identycznych tensorach. Dla wydruków sprawdzamy treść, liczbę arkuszy i rozmieszczenie pól. Nie wymagamy identycznych binarnie PDF-ów z różnych przeglądarek.
- WebGPU, rozbudowany edytor kodu w przeglądarce i uczenie dużych modeli pozostają poza wymaganiami 8.0. [Kolejna wersja](plan-9.0.md) skorzysta z typów, długości, kontekstu i przenośnych testów tej wersji.
