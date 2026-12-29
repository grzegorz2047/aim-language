# Propozycja AIM 7.0 • Generowanie krótkich tekstów i obrazów

[Plan 6.0](plan-6.0.md) · [Północ, animacja z dwóch bajtów](laboratorium-4.md) · [Instalacja 5.0](cli.md)

**Cel dla programisty** — przekaż modelowi sprawdzony wynik, zdefiniuj pola obowiązkowe i wybierz, gdzie dopuszczasz swobodę. Dla zlecenia z drukarni jeden plik ONNX powinien zwrócić decyzję, krótkie potwierdzenie po polsku i opcjonalnie obraz z paskami obciążenia drukarek. Uruchomisz go lokalnie, bez połączenia z usługą i bez kodu źródłowego projektu.

Z propozycji Claude’a bierzemy małą sieć z otwartymi wagami i reguły ograniczające wybór kolejnego symbolu. Z propozycji Antigravity bierzemy kontrolę liczb, jednostek i długości oraz możliwość odtworzenia próby z większym modelem lokalnym. Ten ostatni wariant pozostanie osobnym eksperymentem AIM Lab. W podstawowym wariancie samodzielny graf zawiera wszystko, co jest potrzebne do obliczenia wyjścia. Wersja SafeTensors wymaga ogólnego wykonawcy AIM.

## Wypróbuj już dziś

### Potwierdzenie z jednego grafu

Tę propozycję realizuje [karta zlecenia](../examples/pipeline/ticket.aim). Jeden model układa plan, rysuje wykres i pisze potwierdzenie albo odmawia, gdy terminu nie da się dotrzymać.

```sh
python aim.py test examples/pipeline/ticket.aim examples/pipeline/ticket.test.csv
```

### Pocztówka z animacją

```sh
python examples/lab4/north.py --model examples/lab4/raster.onnx
python examples/lab4/north.py --model examples/lab4/raster.onnx --seed 41 --scale 10 --png moja-tapeta.png
python examples/lab4/north.py --model examples/lab4/raster.onnx --measure 256
```

W [Północy](laboratorium-4.md) źródłem obrazu jest zwykła funkcja AIM. Odtwarzacz zamienia numery kolorów na RGB. [Eksperymentalny kompilator](eksperyment-raster.md) zauważa, które obliczenia można współdzielić w całym wierszu lub kolumnie. Zajęło to w medianie 0,970 ms na obliczenie indeksów kolorów wobec 19,400 ms dla ramki wypisującej cyfry ASCII dla każdego piksela. [Zoptymalizowane C](pomiar-lab4.md) nadal było szybsze. W 7.0 chcemy pozwolić autorowi zwrócić tablicę bajtów wprost.

## Co będzie robił model tekstowy

Poniższy szkic przedstawia proponowaną składnię po 6.0. Nie jest poleceniem dla obecnej wersji. Przykład dotyczy gałęzi z potwierdzonym harmonogramem i identyfikatorem dopuszczonym przez aplikację.

```text
immutable grammar notice(job) {
    choose("Zlecenie ", "Numer zlecenia ")
    copy(job.id)
    choose(". Czas pracy ", ". Planowany czas ")
    copy(job.minutes)
    literal(" min.")
    end
}

generate notice(job) using writer
    max_bytes 256 seed job.seed
    else template(job)
```

Sieć ocenia dopuszczalne warianty słów. Reguła wyklucza pozostałe przejścia, zanim nastąpi wybór. `copy` wstawia dokładne bajty zweryfikowanego pola. Identyfikator `003124` zachowuje zera wiodące. Czas pochodzi z planisty i przed kopiowaniem otrzymuje ustalony zapis dziesiętny. Jednostki i składnia należą do reguły. Dla odmowy odczytu numeru albo braku potwierdzonego planu wybieramy oddzielny komunikat bez obietnicy terminu.

**Zakres gwarancji** — możemy sprawdzić strukturę, jednostki i zgodność z przekazanymi danymi. Gdy człowiek poda błędny numer lub model błędnie odczyta dwie cyfry, poprawne przepisanie numeru nie naprawi tej pomyłki. Zrozumiałość i użyteczność tekstu oceniamy osobno. Przy dwóch możliwych sformułowaniach prosty szablon może być najlepszym rozwiązaniem.

## Etapy od 6.1 do 7.0

Każdy etap ma otrzymać działający przykład, instrukcję dla użytkownika z opisem błędów oraz testy na Windows i Linuksie. Warunkiem rozpoczęcia jest stabilny format rekordów, audyt reguł i składanie programu z [AIM 6.0](plan-6.0.md).

| Etap | Co zrobi użytkownik i co opiszemy | Test przed przejściem dalej |
|---|---|---|
| 6.1 | Połączy wynik jednego bloku z następnym. Określi pochodzenie pól, typy i zachowanie w razie odmowy. | Sprawdzenie portów, długości, pustego wejścia i wszystkich decyzji drukarni. Błąd blokuje wygenerowanie mylącego potwierdzenia. |
| 6.2 | Wytrenuje małą sieć ze słownikiem i tabelą wektorów `embedding`. Porówna ją z modelem n-gramowym i szablonem. | Oddzielne rodziny komunikatów na trening i ocenę. Polski alfabet, nieznane symbole, rozmiar i czas kroku. Jeśli sieć nie daje praktycznej poprawy, zostaje opcją eksperymentalną. |
| 6.3 | Zapisze `immutable grammar`, `literal`, `choose` i `copy`. Wskaże pola o stałym zapisie i dozwolone zakończenia. | Kontrola niedostępnych zakończeń, wielobajtowego UTF-8, zer wiodących, pustych i za długich pól. Podmiana reguły zatrzymuje audyt. |
| 6.4 | Użyje `generate` do 256 bajtów. Wybierze najlepszy dozwolony symbol lub powtarzalne losowanie z ziarnem. | Maskowanie przed wyborem. Puste zbiory przejść, same remisy i niewystarczający budżet. Każda ścieżka kończy się poprawną treścią albo statusem bez urwanego tekstu. |
| 6.5 | Uruchomi kompletny generator jako ONNX lub SafeTensors i odtworzy wynik po przeniesieniu na drugi komputer. | Ograniczona pętla wewnątrz ONNX. Porównanie całych bajtów i statusów dla tego samego ziarna przy ustalonym całkowitym rankingu. Bez ukrytych wywołań Pythona w grafie. |
| 6.6 | Wygeneruje tablicę `u8[H,W]`, dobierze paletę i zapisze obraz. Użyje tej samej funkcji do wykresu obciążeń i krajobrazu. | Zgodność z programem pikselowym dla wszystkich faz wybranych ziaren, osie i rogi, limit pamięci oraz odmowa specjalizacji bez dowodu poprawności. |
| 6.7 | Połączy plan, słowa i obraz w kartę zlecenia. Zobaczy, czy tekst pochodzi z sieci, czy z dozwolonego szablonu. | Liczby i szerokości pasków odpowiadają decyzji. Przy odmowie nie podajemy czasu zakończenia. Uszkodzenie jednego rekordu nie zmienia sąsiednich. |
| 6.8 | Prześledzi odrzucenie krok po kroku. W Lab opcjonalnie podłączy własny lokalny model i odtworzy zapisane szkice offline. | Zmieniony identyfikator wag, przekroczony czas, zła jednostka, dopisana liczba i wyczerpanie prób. Automatyczne testy korzystają z lokalnych próbek. |
| 6.9 | Porówna jakość komunikatów i koszt całego programu z prostszymi metodami. | 10 000 przypadków, ślepa ocena tekstów, pomiary na jednym CPU dla AIM i C. Osobno start, obliczenia, RGB, wyświetlanie i pamięć. |
| 7.0 | Zbuduje kartę zlecenia i samodzielną animację. Dla każdej wystarczy jeden plik źródłowy. | Czysta instalacja, działanie po odłączeniu danych i źródeł, ponowienie testów 5.0 i 6.0, specyfikacja formatu, migracja, recenzja. |

## Jak zdecydujemy, co włączyć do wydania

- **Tekst.** W zestawie co najmniej 10 000 przypadków wymagamy zera przyjętych odpowiedzi z błędnym schematem, polem lub jednostką, także dla wag losowych i skrajnych. Zmierzymy też pokrycie. Wszystkie poprawne rekordy, dla których istnieje dopuszczalny tekst w budżecie, muszą dać pełną treść. Każdą odmowę i każde użycie szablonu raportujemy osobno. Dobry wynik nie może polegać na odrzuceniu wszystkiego.
- **Przydatność.** Porównamy anonimowo co najmniej 100 par wiadomości na tych samych zleceniach. Oceniający ma zrozumieć status, termin i dalsze działanie. Pokażemy wygrane, remisy i błędy względem szablonu. Lepsze przewidywanie kolejnego znaku samo w sobie nie rozstrzyga tej próby.
- **Obraz.** Na opisanym komputerze odniesienia celem jest p95 do 33,33 ms dla klatki 192 × 108 wraz z RGB, przez co najmniej 256 faz. Podajemy też liczbę spóźnionych klatek i oddzielny pomiar okna. Porównanie z C musi mieć te same wejścia, wynik, precyzję, zakres pomiaru i dostęp do wstępnych obliczeń. Osobno pokazujemy koszt pamięci i przygotowania.
- **Większy model lokalny.** Użytkownik sam wskazuje plik wag. Zapisujemy jego skrót, wersję reguły, ziarno, ograniczenia i kod decyzji. Wariant laboratoryjny ma limit czasu, długości i liczby prób. Odtworzenie zapisanego szkicu sprawdza deterministyczny weryfikator. Nie obiecujemy odtworzenia tekstu zewnętrznego modelu na innym sprzęcie. Przenośny przykład i testy wydania działają bez tego adaptera.
