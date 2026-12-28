# Długie nagrania · znajdź krótkie dźwięki

Otwórz **[Nagrania.html](Nagrania.html)**. Jeżeli widzisz kod na GitHubie, pobierz sam plik i otwórz go w aktualnej przeglądarce z obsługą JavaScript i WebAssembly. Możesz odłączyć sieć. Nie potrzeba instalacji, serwera ani konta.

Masz kilka godzin nagrania i szukasz kilku sekund hałasu? Aplikacja wskaże miejsca, w których poziom dźwięku przekroczył wybrany próg. Odsłuchasz je osobno, zapiszesz krótkie fragmenty WAV albo otworzysz znaczniki w Audacity. Taką potrzebę opisał [użytkownik szukający krótkiego hałasu w wielogodzinnym pliku](https://www.reddit.com/r/audio/comments/1bqpaz2) 29 marca 2024 r.

## Sprawdź w minutę

1. Po otwarciu widzisz 65 sekund syntetycznego szumu. Odtwarzanie rozpocznie się dopiero po Twoim kliknięciu. Domyślne ustawienia wyznaczają cztery zdarzenia.
2. Wybierz **Odsłuchaj** przy drugim wyniku. Zdarzenie zaczyna się w 14,4 s, kończy w 16,9 s. Pośrodku jest przerwa długości 100 ms. Fragment zawiera dodatkową sekundę przed i po zdarzeniu. Jeżeli przeglądarka nie zezwoli na automatyczny start po kliknięciu, użyj odtwarzacza.
3. Ustaw **Łącz do** na 0 ms i kliknij **Przelicz zdarzenia**. Zobaczysz pięć wyników. Ustaw **Minimum** na 20 ms i przelicz ponownie. Dojdzie krótki impuls od 34,2 s.
4. Zaznacz interesujące Cię pozycje i wybierz **Pobierz CSV** albo **Audacity TXT**. Bez zaznaczeń otrzymasz całą listę. Przycisk **Przykład** ponownie ładuje syntetyczny plik z domyślnymi ustawieniami.

## Otwórz własne nagranie

Wybierz **Otwórz WAV** albo upuść jeden plik w oknie. Podczas skanowania możesz kliknąć **Przerwij**. Duży plik wymaga odczytu wszystkich próbek, więc poczekaj na zakończenie. Aplikacja zapamiętuje dwa poziomy co 20 ms, dzięki czemu kolejne próby z innym progiem nie wymagają ponownego odczytu całości.

| Ustawienie | Co zmienić |
|---|---|
| Próg od −96 do −1 dBFS | Gdy nie widać cichych zdarzeń, przesuń w lewo. Gdy tło tworzy jedno ciągłe zdarzenie, przesuń bliżej zera. |
| Szczyt | Reaguje na największą wartość bezwzględną próbki w komórce. Przydatny przy krótkich impulsach. |
| RMS | Wybiera średnią kwadratową amplitudy. Pojedyncze trzaski mają mniejszy wpływ. |
| Minimum 20–60 000 ms | Suma aktywnych komórek potrzebna do zachowania zdarzenia. Wybieraj wielokrotności 20 ms. |
| Łącz do 0–5000 ms | Przerwa nie dłuższa od tej wartości może łączyć dwa wystąpienia. Cisza nie wlicza się do minimum. |

Po każdej zmianie wybierz **Przelicz zdarzenia**. Nad listą widać ustawienia, dla których powstał wynik. Przeliczenie od nowa usuwa zaznaczenia po potwierdzeniu. Nagranie stereo sprawdzamy na obu kanałach i wybieramy wyższy poziom, więc przeciwne fazy nie wygaszają zdarzenia.

Zielone miejsca na wykresie odpowiadają zdarzeniom, żółte pole oznacza zakres odsłuchu. W widoku całego nagrania wiele dźwięków może zajmować pojedynczy piksel. Korzystaj z listy i dokładnych czasów. Możesz ją uporządkować według początku, najwyższego szczytu w aktywnych komórkach lub czasu trwania razem z przerwami.

## Odsłuch i eksport

- **Odsłuchaj** przygotowuje wyłącznie fragment wybranego zdarzenia z zapasem do sekundy z każdej strony. Jedna porcja ma najwyżej 12 sekund. W długim zdarzeniu korzystaj z przycisków **Wcześniej**, **Dalej** i **Najgłośniej**. Kliknięcie wolnego miejsca na osi wybiera fragment wokół wskazanego czasu.
- **Zapisz fragment WAV** pobiera aktualną porcję odsłuchu wraz z zapasem, w PCM 16-bitowym z zachowaniem częstotliwości i liczby kanałów. Inne głębie bitowe są przeliczane. Oryginał pozostaje bez zmian.
- **Pobierz CSV** zapisuje identyfikator zdarzenia, początek, koniec i długość w sekundach oraz poziom szczytowy w dBFS. Separatorem jest średnik, a znakiem dziesiętnym przecinek.
- **Audacity TXT** zapisuje początek i koniec w sekundach z kropką oraz nazwę zdarzenia. Kolumny są oddzielone tabulatorami. Otwórz oryginał w Audacity i użyj polecenia importu etykiet. [Opis formatu w instrukcji Audacity](https://manual.audacityteam.org/man/importing_and_exporting_labels.html) wyjaśnia obsługę etykiet obszarowych.
- Oba zestawienia zachowują kolejność chronologiczną. Obejmują zaznaczenia ze wszystkich stron albo wszystkie zdarzenia, jeśli niczego nie zaznaczono. Czasy dotyczą granic zdarzeń **bez zapasu na odsłuch**.

**Prywatność.** Plik źródłowy pozostaje na urządzeniu. Strona działa bez połączeń sieciowych, dostępu do mikrofonu i zapisu w pamięci trwałej przeglądarki. **Zamknij plik** usuwa z aplikacji bieżące wyniki i zwalnia jej odwołanie do odsłuchu. Pobrane przez Ciebie pliki zostają na dysku. Zapisywany fragment może zawierać dźwięk sprzed zdarzenia i po nim, więc sprawdź go przed udostępnieniem.

## Granice działania

- Do 24 godzin. WAV RIFF lub RF64 z prostym pierwszym blokiem `ds64` bez tabeli dodatkowych rozmiarów. Jedna sekcja audio. PCM 8, 16, 24 lub 32 bity oraz IEEE float32, mono i stereo, od 8 do 192 kHz. Obowiązuje limit rozmiaru samego formatu. Klasyczny RIFF mieści około 4 GiB. Dla większych plików potrzebny jest RF64 i obsługa przez system plików oraz przeglądarkę.
- Inne formaty, np. MP3, AAC, FLAC lub dźwięk z filmu, trzeba wcześniej wyeksportować do obsługiwanego WAV. Nie wystarczy zmienić rozszerzenia. Nie sprawdzaliśmy odtwarzania wszystkich częstotliwości na wszystkich urządzeniach.
- To wykrywanie poziomu dźwięku, bez rozpoznawania przyczyny hałasu, mowy i transkrypcji. Głośne tło może zasłonić poszukiwany sygnał. Wyniki sprawdzaj odsłuchem.
- Granice wynikają z siatki 20 ms. Aktywna komórka ma poziom co najmniej równy progowi. Poziomy są zaokrąglane w dół do całych dBFS. Próbki float32 wykraczające poza ±1 są ograniczane do tego zakresu. Ostatnia niepełna komórka liczy się do minimum jak pełna, lecz czas końca zdarzenia nigdy nie wykracza poza plik.
- Przy ponad 20 000 wyników aplikacja prosi o zmianę parametrów. Nie wydaje obciętej listy. Zwiększ minimum, połącz dłuższe przerwy albo przesuń próg bliżej zera.

## Co liczy AIM

[wave.js](wave.js) odczytuje strukturę WAV i kolejne bloki do 1 MiB. Tworzy po dwa bajty indeksu na komórkę, czyli 360 000 B na godzinę i 8 640 000 B dla 24 godzin. Są to rozmiary samego indeksu. Przeglądarka potrzebuje też miejsca na bloki, wyniki, wykres i krótki odsłuch. Nie dekoduje całego nagrania do bufora audio.

[zdarzenie.aim](zdarzenie.aim) wybiera miarę, porównuje ją z progiem, liczy aktywne komórki do osiągnięcia minimum, łączy przerwy i ostatecznie przyjmuje albo odrzuca zdarzenie. W każdej ramce dostaje poprzedni stan. Dodatkowa ramka końcowa domyka zdarzenie na końcu pliku. JavaScript zachowuje granice i poziom szczytowy zgodnie z odpowiedziami AIM oraz przygotowuje odsłuch i eksport. To deterministyczny program bez treningu na nagraniach. Dostępne są [SafeTensors](zdarzenie.safetensors), [ONNX](zdarzenie.onnx) i osadzony w stronie [WebAssembly](zdarzenie.wasm).

Opis WAV opiera się na dokumentacji [formatów Microsoft](https://learn.microsoft.com/en-us/windows/win32/api/mmreg/ns-mmreg-waveformatex), [WAVEFORMATEXTENSIBLE](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ksmedia/ns-ksmedia-waveformatextensible) i [specyfikacji RF64 EBU](https://tech.ebu.ch/docs/tech/tech3306v1_1.pdf).

## Budowa i testy

W środowisku AIM wykonaj z katalogu projektu podane polecenia. Do testów Wasm potrzeba Node.js, a do uruchomienia przeglądarek Playwright z `site/node_modules` oraz odpowiednich przeglądarek.

```console
python -B demos/lab17/build.py
python -B -m unittest discover -s demos/lab17 -v
node demos/lab17/check.mjs
node demos/lab17/check.mjs --firefox
```

Dla GitHub Pages można wygenerować sam plik HTML.

```console
python -B demos/lab17/build.py --output dist/site/nagrania.html
node demos/lab17/check.mjs dist/site/nagrania.html
node demos/lab17/check.mjs dist/site/nagrania.html --firefox
```

Wszystkie 5056 prób przejść detektora porównujemy z niezależnym obliczeniem. Sprawdzamy pięć formatów próbek, dwa układy kanałów i cztery częstotliwości. Test RF64 symuluje odczyt nagłówka i końcówki wirtualnego pliku o rozmiarze ponad 4 GiB.

Test Chrome i Firefoksa zapisuje tymczasowy dwugodzinny WAV PCM 16-bit mono 8 kHz, sprawdza przerwanie i pełne skanowanie offline, po czym usuwa ten plik. W obu przeglądarkach analiza odczytała 115 200 044 B, w tym nagłówek, a największy blok liczył 1 048 320 B. Nie było dodatkowego odczytu przy ponownym wyszukiwaniu. Wykryto wszystkie trzy syntetyczne zdarzenia, w tym zdarzenie na granicy bloków i ostatnie 400 ms. Test sprawdza też odsłuch z wyciszonym odtwarzaczem, format pliku znaczników i eksport WAV. Nie wykonano pełnego skanu 24-godzinnego pliku ani testu na fizycznym telefonie.

Osobny [eksperyment indeksowania okien i porównanie z C](pomiar.md) opisuje, kiedy warto liczyć profil raz i wielokrotnie przeszukiwać jego wyniki. Pomiary tej próby dotyczą oddzielnego problemu obliczeniowego.
