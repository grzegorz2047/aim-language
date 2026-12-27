# Propozycja AIM 4.0 • Wiele decyzji w jednym wywołaniu

**Stan projektu** · Wydana wersja to [AIM 3.0](https://github.com/grzegorz2047/aim-language/releases/tag/v3.0). Poniższe etapy, polecenia, składnia i progi wydajności są propozycją do oceny. Działający dziś [eksperyment z ramkami](proba-ramki.md) można powtórzyć bez zmiany kompilatora.

**Cel użytkownika** · Wyobraź sobie skaner formularzy. Dostarcza jednocześnie 1024 pola po 64 bajty. Chcesz jednym wywołaniem przekazać je do modelu, odebrać odpowiedzi w tej samej kolejności i odłożyć do weryfikacji tylko pola z błędem lub zbyt słabym wynikiem. Wystarczy pojedynczy ONNX z regułami i wagami. Drugi wariant to SafeTensors z ogólnym wykonawcą AIM.

[Plan 5.0](plan-5.0.md) wykorzystuje tę samą możliwość do jednoczesnej oceny wielu propozycji decyzji.

## Skąd pomysł

Dzisiaj [krok wykonania AIM](format.md#jeden-krok-sieci) aktualizuje stan przez mnożenia z macierzami W i V. Jest to potrzebne m.in. dla programu, w którym kolejny odczyt zależy od poprzedniego. Natomiast przy [wyborze liczby stanowisk](laboratorium.md) każda pełna para bajtów oznacza osobne pytanie.

W [próbie technicznej](proba-ramki.md) zapisaliśmy decyzje tego przykładu ręcznie w grafie ONNX bez pętli po bajtach, z oryginalnymi wagami klasyfikatora. Sprawdziliśmy 65 536 par, włącznie z błędnymi wartościami ryzyka. Dla jednej pary mediana wyniosła 27,15 µs wobec 1359,95 µs w strumieniowym ONNX 3.0. Python z tablicą wszystkich odpowiedzi osiągnął 0,30 µs. Dla 1024 par najszybsze było NumPy z tablicą. Wyniki są lokalne. Nowy graf obsługuje tylko pełne pary. Zysk względem 3.0 uzasadnia pracę nad kompilatorem, a przykład pokazuje też, kiedy zwykła tablica jest lepszym wyborem.

W [kolejnej próbie na cyfrach](proba-cyfry.md) pełna partia czterech pól zajęła 26,00 µs wobec 36,15 µs w najszybszym z czterech wariantów NumPy. Dla jednego pola wygrało NumPy. Przetwarzanie wielu gotowych pól to pierwszy kandydat do automatycznej optymalizacji.

## Co napisałby użytkownik

Projekt składni dla uproszczonego odpowiednika [press.aim](../examples/lab/press.aim). Wartość `output 2` oznacza górną granicę dwóch bajtów odpowiedzi na wiersz. Poniższy zapis nie jest jeszcze przyjmowany przez AIM 3.0.

```text
immutable model presses from "capacity.safetensors"

frame job: [u8; 2] output 2 {
    if job[1] > 15 {
        print "?\n"
    } else {
        if job[0] == 0 { print "-" } else { print presses(job) }
        print "\n"
    }
}
```

Proponowana komenda `aim build press_frames.aim --target frames` utworzy oba modele. `aim run press_frames.onnx --bytes 100 0 100 5 100 7 0 16` powinno zwrócić cztery wiersze.

```text
2
4
0
?
```

Ostatnia odpowiedź to przewidziana w kodzie decyzja o złym zakresie danych. Jej status techniczny wynosi 0. Taka odpowiedź różni się od błędu wykonania, np. próby dzielenia przez zero.

## Umowa wykonania

- Ramka to niezależny rekord o stałej liczbie bajtów. Przy rozmiarze partii B model przyjmuje `input uint8[B,F]`. Wymiary F i limit odpowiedzi M wynikają z programu. Wynik tworzą `output uint8[B,M]`, `length int64[B]` i `status int64[B]`. Część za `length` jest wyzerowana. Pusty wsad daje zero wierszy. Model oraz CLI podają obsługiwany zakres B i koszt pamięci.
- Każdy wiersz zaczyna od stanu początkowego. Błąd w jednym wierszu zeruje jego długość i dane. Zachowujemy numer pierwszego błędu w kolejności programu. Wiersze poprawne pozostają dostępne. W CLI domyślny tryb tekstowy zachowuje dotychczasową zasadę wstrzymania całego wyjścia przy błędzie. Proponowane `--rows-json` udostępnia wszystkie wiersze ze statusem i bajtami oraz zwraca niezerowy kod procesu, gdy wystąpi błąd.
- W zwykłym wejściu bajtowym niepełna ostatnia ramka oznacza błąd rozmiaru. Opcjonalny adapter strumieniowy przechowuje do F−1 bajtów i wykrywa niepełną ramkę dopiero przy końcu wejścia. Dotychczasowy [program drukarni](../examples/lab/press.aim) nadal może sam obsłużyć ten przypadek przez `!`.
- Pierwsza wersja obsługuje stałe indeksy, ograniczone operacje całkowitoliczbowe, warunki, wywołania modeli tylko do odczytu i wyjście o znanym limicie. Dla `learn`, `teach`, współdzielonego stanu, nieobsługiwanej pętli lub nieznanego limitu wyjścia kompilator podaje miejsce i powód odmowy. Dotychczasowa ścieżka pozostaje dostępna dla programów sekwencyjnych, w tym [uczącego się czujnika](aim-3.0.md).
- Wagi klasyfikatorów i parametry reguł są jawne. Kompilator buduje sieć przekształceń tensorowych ze stałymi maskami i połączeniami. ONNX używa standardowych operatorów, SafeTensors zapisuje wagi i opis połączeń z zamkniętego, wersjonowanego zbioru. Obie ścieżki działają po usunięciu źródeł. Żadna nie wymaga kodu konkretnego zadania po stronie hosta.

## Kolejność wdrażania

| Etap | Co dostaje użytkownik | Test odbioru | Dokumentacja po polsku |
|---|---|---|---|
| 3.1 | Powtarzalny pomiar całego programu i samego klasyfikatora | Te same wejścia w 3.0, Pythonie i opcjonalnie C, kontrola poprawności przed pomiarem. Raport odróżnia czas uruchomienia, pojedynczej odpowiedzi i partii | Jak odtworzyć wynik i wybrać porównywalną metodę |
| 3.2 | Deklaracja `frame`, typ wejścia i limit wyjścia | Przyjęcie poprawnej deklaracji. Odmowa przy możliwym przekroczeniu M, ukrytej aktualizacji przez funkcję albo zależności między wierszami | Jak przepisać pętlę odczytu i kiedy zachować strumień |
| 3.3 | Klasyfikator przyjmujący B wektorów w jednym wywołaniu | Wagi identyczne z pierwowzorem. Przypadki B = 0, 1, 4, 32, 1024. Remisy, bliskość progu, niezgodne cechy i klasy | Jak przenieść gotową sieć i podać macierz próbek |
| 3.4 | Kompilator ramki do samodzielnego grafu ONNX | Wszystkie 65 536 par drukarni zgodne z niezależnym obliczeniem. Sprawdzenie grafu poza AIM. Brak pętli po bajtach w tym przykładzie | Jak uruchomić graf z ONNX Runtime i odczytać trzy wyjścia |
| 3.5 | Taki sam program jako otwarte wagi SafeTensors | Oba formaty zgodne z wykonaniem pojedynczych rekordów. Odrzucenie złych kształtów i błędnych połączeń przed alokacją dużych tablic | Układ wag, rozmiar partii i zużycie pamięci |
| 3.6 | Izolacja błędów i odpowiedzi różnej długości | Puste odpowiedzi, powtórzenia, błędny środkowy wiersz, zamiana kolejności i 90% dopełnienia. Sprawdzić również nieaktywną gałąź z dzieleniem przez zero | Obsługa statusów, `--rows-json` i ponowne przetwarzanie pojedynczego rekordu |
| 3.7 | Adapter przyjmujący dowolne porcje bajtów oraz zapis końcówki | Wszystkie miejsca podziału, zapis i wznowienie w połowie rekordu, podwójne zakończenie, urwany rekord, niezależne kopie przez `fork` | Integracja z plikiem, skanerem i dotychczasowym `--stream` |
| 3.8 | Inspekcja, wymiana wag i audyt nowego formatu | Zgodna wymiana zmienia tylko wskazane tensory. Odrzucenie zmiany reguł, kolejności klas i modyfikacji `immutable`. Wyraźny błąd przy próbie wczytania starego stanu po zmianie wag | Migracja z 3.0 i powrót do poprzedniego modelu |
| 3.9 | Kandydat wydania z drukarnią, odczytem pól i oceną sygnału | Na tych samych wejściach sprawdzić pełne odpowiedzi, pamięć, p50, p95 i przepustowość. Zapis wyników także dla przegranych porównań | Receptury dla małych zapytań i dużych partii |
| 4.0 | Stabilna specyfikacja, kompilator i gotowe modele | 67 dotychczasowych przypadków zgodności i nowy zestaw ramek na Windows oraz Ubuntu. Uruchomienie pobranej paczki w czystym środowisku | Przewodnik wdrożeniowy, format portów, przykłady i rozwiązywanie błędów |

## Co musi ustalić kompilator

1. W raporcie optymalizacji oddzielić liczbę kroków od rozmiaru wag. Obecne [`--layout auto`](rzadkie-wagi.md) wybiera zapis według rozmiaru. Proponowany `--target frames` zmieni sposób wykonania.
2. Przed tworzeniem grafu zapisać zależności między operacjami, typy i maksymalną długość wyjścia. Maski warunków muszą uwzględniać ocenę od lewej do prawej. Sam wybór wyniku operatorem `Where` nie zapewnia pominięcia obliczeń w nieaktywnej gałęzi. Przed wykonaniem takiej gałęzi należy podstawić bezpieczny indeks lub dzielnik, a jej wynik i status pominąć.
3. Wykluczyć zmianę kolejności operacji zależnych od historii. Dla niezależnych wierszy sprawdzić zgodność także po odwróceniu kolejności wejścia i po wstawieniu duplikatów. Wykonanie każdego wiersza osobno jest wzorcem.
4. Przechowywać wersję układu stanu oddzielnie od wersji kompilatora. Po zmianie grafu ponownie sprawdzić kontrakty wymiany i zgodność zapisanych stanów. Nie przenosić pozycji wykonania do innego programu.

## Jak ocenimy wydajność

**Cel inżynierski** · Dla co najmniej dwóch z trzech programów z 3.9 chcemy co najmniej dziesięciokrotnego wzrostu przepustowości względem 3.0 przy B = 1024 na tym samym CPU. W obu wersjach porównujemy całe 1024 rekordy w jednym wejściu, z pakowaniem i odbiorem odpowiedzi. Wynik prototypu dla jednej pary nie zalicza tego testu. Osobno sprawdzamy p95 dla B = 1. Przy regresji powyżej 10% zostawiamy dotychczasowe wykonanie jako domyślne tam, gdzie jest dostępne, i pokazujemy koszt wyboru.

**Osobny cel badawczy** · Wskazać rzeczywiste zadanie, na którym cały program z kompilatora pokonuje najszybszą zmierzoną, poprawną wersję porównawczą. Przed końcowym pomiarem zamrażamy warianty i odrębne dane testowe. Porównujemy wersje biblioteczne, wektoryzację i tablice, jeśli mieszczą się w uzgodnionym budżecie. Dla C podajemy kompilator, flagi, koszt przejścia przez interfejs i czas bez tego narzutu. Porównanie z Pythonem nie daje wyniku dla C.

- Mierzymy B = 1, 4, 32 i 1024. Oddzielnie raportujemy opóźnienie pojedynczego wywołania, przepustowość, szczyt pamięci procesu, rozmiar modelu, przygotowanie danych, kompilację i wczytanie.
- Jedna maszyna, ten sam limit wątków, wspólne dane, identyczny zakres pracy i dostęp do takiej samej wiedzy wstępnej. Po rozgrzewce zmieniamy kolejność metod w co najmniej pięciu niezależnych seriach. Surowe czasy, dane o środowisku i ziarna w raporcie.
- Cel dowodowy dla deklaracji o przewadze to co najmniej 10% krótsza mediana w każdej serii bez pogorszenia p95 i bez utraty zgodności wyników. Zysku samej warstwy klasyfikacji nie przypisujemy całemu programowi. Jeśli urządzenia różnią się wynikiem, wskazujemy oba.
- Wspólny warunek poprawności to zgodność bajtów, kolejności i statusów. Dla klasyfikatorów porównujemy również decyzje blisko progów, logity i miary jakości na oddzielnym zbiorze. Jeśli zmiana kolejności sumowania wpływa na decyzję, potrzebna jest zgodna ścieżka obliczeń lub jawna odmowa optymalizacji.

**Pierwszy krok po akceptacji** · Przygotować zestaw z 3.1 dla [drukarni](laboratorium.md), [czytnika](cyfry.md) i czujnika w trybie odczytu. Zachować pliki 3.0 jako stały punkt odniesienia. Dopiero wtedy zamrozić składnię 3.2.
