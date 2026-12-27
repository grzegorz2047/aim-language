# Pauza · AIM Lab 09

**Skróć długie przerwy w nagraniu lektorskim i zachowaj naturalne odstępy.** Pauza pokazuje dokładnie, ile sekund i w którym miejscu ubędzie. Wybierasz cięcia, potem zapisujesz kopię nagrania albo listę regionów dla Audacity. Wszystko działa lokalnie.

[Otwórz folder programu](../examples/lab9/) · [Źródło AIM](../examples/lab9/gap.aim) · [ONNX](../examples/lab9/gap.onnx) · [SafeTensors](../examples/lab9/gap.safetensors) · [Porównanie z C](laboratorium-9-pomiar.md)

## Pierwsze 30 sekund

Po [instalacji AIM](cli.md) w Windows uruchom [Pauza.cmd](../examples/lab9/Pauza.cmd). Na innych systemach uruchom `python examples/lab9/studio.py` z głównego katalogu projektu. Okno wymaga Tk. Program otwiera techniczny przykład stereo z szumem zamiast głosu. Nie odtwarza go samoczynnie.

1. W tabeli są dwie wewnętrzne przerwy, 2,18 s i 1,50 s. Przy domyślnych ustawieniach obie zostaną skrócone do 0,50 s. Nagranie skróci się z 10 do 7,32 s.
2. Zaznacz pierwszą przerwę. W Windows przyciski **Posłuchaj przed** i **Posłuchaj po** odtwarzają symulację tego pojedynczego cięcia z otoczeniem, do 5 s. Zmień decyzję spacją lub dwuklikiem. Jeśli pominiesz pierwszą, zostanie 9 s nagrania.
3. Kliknij **Otwórz WAV…** i wskaż własny plik PCM 16 bitów, mono lub stereo, 8000–65535 Hz. Próg −48 dBFS oznacza, że na każdym kanale każda próbka przerwy ma wartość bezwzględną najwyżej 130 z 32768. Przy cichym głosie spróbuj −55 dBFS, przy szumie tła ostrożnie podnieś próg do −42 dBFS.
4. **Minimum** określa, od ilu ms wolno skracać. **Zostaw** określa łączny czas pozostawiony w każdej takiej pauzie. Parametry wprowadza się w pełnych milisekundach. Wybierz położenie przerw i kliknij **Przelicz**. Powtórzenie analizy zeruje ręczne wybory.
5. Sprawdź propozycje, zwłaszcza w pobliżu oddechów, szeptu i zamierzonych pauz. **Zapisz nowy WAV…** wymaga nowej nazwy. **Etykiety TXT…** zapisuje wyłącznie miejsca przeznaczone do wycięcia, na osi czasu **oryginału**. Wczytaj oryginał do Audacity, a następnie zaimportuj etykiety przez menu pliku. Zastosowano [standardowy format etykiet Audacity](https://manual.audacityteam.org/man/importing_and_exporting_labels.html). Test obejmuje odczyt czasów z TXT, bez uruchamiania Audacity.

### Gdy lista cięć jest pusta

Przy analizie środka lub całego nagrania pod tabelą oraz w terminalu może pojawić się wskazówka o szumie. Wystarczy jedna próbka ponad progiem, aby podzielić przerwę. Przy domyślnych −48 dBFS możesz wypróbować −42 dBFS i ponownie wybrać **Przelicz** albo uruchomić CLI z `--db -42`. To propozycja do sprawdzenia. Program nie podnosi progu sam, nie skanuje ponownie i nie przewiduje liczby cięć. Odsłuchaj wynik, ponieważ podniesienie progu może usunąć ciche głoski. Jeśli nagranie jest krótsze od minimum albo interesują Cię tylko brzegi, sprawdź czas i zakres.

## Bez okna

Wiersz poleceń pokazuje plan. Plik powstaje dopiero po dodaniu `-o` albo `--labels`. Numery do pominięcia obowiązują dla tego samego nagrania i ustawień.

```powershell
python examples/lab9/pauza.py --scope all
python examples/lab9/pauza.py rozdzial.wav --minimum 1200 --keep 500 --db -48
python examples/lab9/pauza.py rozdzial.wav --minimum 1200 --keep 500 --db -48 --skip 1 --labels pauzy.txt
python examples/lab9/pauza.py rozdzial.wav --minimum 1200 --keep 500 --db -48 --skip 1 -o krocej.wav
```

Zakres `--scope` przyjmuje `middle` (domyślnie), `start`, `end`, `edges` lub `all`. Zawartość całkowicie cichego pliku pozostaje bez zmian. Dla SafeTensors dodaj `--model safetensors`. Opcja `--native-scan` kompiluje szybszy detektor C w katalogu tymczasowym, wymaga GCC i maszyny little endian. Decyzje nadal podejmuje AIM. Przy jednym krótkim nagraniu koszt kompilacji może przewyższać oszczędność czasu.

## Gdzie działa AIM

[Program Pythona](../examples/lab9/pauza.py) odczytuje WAV w blokach po 262 144 ramek, porównuje próbki z progiem i łączy przerwy na granicach bloków. Pomija przedziały poniżej najmniejszego dozwolonego minimum 20 ms. Dłuższe grupuje w partie do 65 536 rekordów. Skrajne przerwy oznacza według ich miejsca w pliku.

[gap.aim](../examples/lab9/gap.aim) sprawdza poprawność ustawień, wybiera przerwy do skrócenia, przelicza czas na całkowitą liczbę ramek i rozdziela je między końce przerwy. To deterministyczne reguły skompilowane do otwartych tensorów i grafu. Program nie był trenowany i nie rozpoznaje mowy.

| Pole wejścia | Znaczenie |
|---|---|
| 4 × u16le | Długość przerwy w pełnych ms ograniczona do 65535, minimum 20–65535 ms, zostaw 1–8000 ms mniej niż minimum, liczba Hz |
| Bajt położenia | 0 cały plik, 1 środek, 2 początek, 4 koniec |
| Maska | Suma wybranych wartości 1, 2, 4 |

Wynik jednobajtowy 0 oznacza pominięcie, 255 błędne dane. Siedem bajtów oznacza położenie oraz dwa 24-bitowe liczniki little endian pozostawianych ramek. Dla 501 ms przy 44 100 Hz model pozostawia 22 095 ramek, w środku odpowiednio 11 047 i 11 048. Zaokrąglenie w górę daje nadmiar mniejszy niż jedna ramka. Gwarancja dotyczy wykrytego przedziału przy ustalonym progu. Ucho może odbierać przerwę inaczej.

Python kontroluje plan, sprawdza zgodność próbek przy ponownym odczycie i zapisuje kopię. Pozostałe próbki PCM są identyczne. Nagłówki i metadane oryginału nie są kopiowane. Potrzebne jest miejsce na tymczasowy WAV i wynik. Montaż obu kanałów jest wspólny. Osobne ścieżki, obraz i napisy utracą synchronizację. Program nie dodaje przenikania dźwięku, więc zwłaszcza przy wysokim progu może być słychać łączenie. Szum ponad progiem może podzielić przerwę na odcinki za krótkie do wykrycia.

## Skąd pomysł

11 lipca 2026 r. [narrator na forum Audacity](https://forum.audacityteam.org/t/truncate-silence-issue-on-macos-26-5-2/153297) zgłosił pozostawienie 0,374 s zamiast 0,5 s przy skracaniu środkowej przerwy. 22 października 2026 r. [inny użytkownik opisał wyrównywanie pauz w długich audiobookach](https://forum.audacityteam.org/t/truncate-silence-issues/154652). Jego problem z oknem wersji beta ustąpił po aktualizacji. To dwa opisy potrzeb. Nie mierzą skali zainteresowania ani jakości bieżącego Audacity. Sprawdzono 27 grudnia 2026 r.

## Sprawdzenie i odbudowa

```powershell
python aim.py test examples/lab9/gap.aim examples/lab9/gap.test.csv
python -m unittest -v tests.test_lab9_pause
python aim.py build examples/lab9/gap.aim
```

Dwa modele są już w repozytorium. Ostatnie polecenie odtwarza je przy źródle. Próby czułości i dokładności dotyczą technicznych sygnałów syntetycznych. Ocena komfortu słuchania prawdziwych audiobooków wymaga osobnego badania.
