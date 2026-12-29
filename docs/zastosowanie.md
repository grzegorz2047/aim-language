# Kiedy warto użyć AIM

[English](en/zastosowanie.md) · **Polski**

Wyobraź sobie stanowisko odczytujące papierowe formularze bez dostępu do sieci. Skaner dostarcza już wycięte pola, a oprogramowanie stanowiska przyjmuje aktualizacje w postaci jednego pliku ONNX. Dostawca chce poprawiać rozpoznawanie pisma bez zmiany zasad obsługi pustych pól, błędnych danych i niepewnych decyzji.

W [źródle czytnika](../examples/digits/reader.aim) reguły zapisujesz raz. Kompilator koduje je w wagach sterujących i dołącza wytrenowany klasyfikator. Do odczytu wystarczy ONNX Runtime na CPU i aplikacja, która poda bajty oraz odbierze wynik i status. Urządzenie nie potrzebuje kompilatora, pliku CSV ani rozszerzeń z własnymi operatorami. W wariancie [strumieniowym](strumienie.md) aplikacja przekazuje też stan pomiędzy wywołaniami.

## Jak sprawdzić, czy to działa

1. Wykonaj [przykład z cyframi](cyfry.md). Pierwsze pięć pól daje kolejno `0`, `1`, `?`, `3`, `4`. Trzeci znak trafia do ponownego odczytu. Wartość oczekiwaną poznaje tylko skrypt prezentujący wynik.
2. Oceń koszt sprawdzania ręcznego. Na 1797 polach ze [zbioru UCI](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) próg 90 skierował 223 do sprawdzenia. Spośród 1574 przyjętych odczytów 9 było błędnych. Jeśli każda pomyłka ma poważne konsekwencje, sam próg nie wystarczy.
3. Przećwicz aktualizację bez ponownego budowania programu. W [przykładzie ze znakami](symbole.md) przygotuj oba zestawy wag i wykonaj kroki 1 oraz 2. Poniższe polecenia sprawdzą zakres zmian i jakość nowej sieci w tym samym oknie PowerShell.

```powershell
.\aim.cmd audit "$d/reader.opt.stream.onnx" "$d/reader.opt.stream.updated.onnx" --model symbol --require-change
.\aim.cmd evaluate "$d/reader.opt.stream.updated.onnx" "$d/data/test.csv" --model symbol --threshold 90
```

[Audyt](audyt.md) powinien potwierdzić, że zmieniły się wyłącznie parametry sieci `symbol`. Na syntetycznym teście druga sieć rozpoznała poprawnie 90 z 90 obrazów, w tym 88 z oceną co najmniej 90. Na koniec wykonaj krok 3 przykładu ze znakami. Sprawdza on również obsługę pustego i niepełnego wejścia w samym ONNX.

## Granice zastosowania

Czytnik cyfr przyjmuje po 64 bajty wartości od 0 do 16. Znalezienie pól na stronie i przygotowanie ich ze skanu pozostaje zadaniem systemu wejściowego. Wyniki z UCI nie pozwalają przewidzieć liczby błędów na formularzach danej firmy. Przed wdrożeniem sprawdź próbki z docelowego skanera i od innych osób niż te, których pismo posłużyło do treningu.

AIM ma ograniczoną pamięć i liczbę kroków na bajt. Jeśli liczy się przede wszystkim szybkość wykonania prostych reguł, [zmierz czas i pamięć](profilowanie.md) na docelowym urządzeniu. Rozmiar modelu rzadkiego może być znacznie mniejszy przy dłuższym czasie wykonania.

## Co wyróżnia AIM

Kompilacja programu do wag ma precedensy. [Tracr](https://github.com/google-deepmind/tracr) przekształca programy RASP w wagi transformera. [Percepta](https://github.com/Percepta-Core/transformer-vm) opisuje wykonywanie programów w maszynie opartej na transformerze. [Hummingbird](https://github.com/microsoft/hummingbird) zamienia wytrenowane klasyczne modele uczenia maszynowego na obliczenia tensorowe. Można też [samodzielnie budować i łączyć grafy ONNX](https://onnx.ai/onnx/intro/converters.html).

W AIM można opisać obsługę strumienia, reguły decyzji i trening w jednym projekcie, a następnie wymienić tylko wskazany klasyfikator i porównać obie wersje bez źródeł. To praktyczna cecha zestawu narzędzi. Nie znaleźliśmy podstaw do stwierdzenia, że tego zadania nie da się wykonać w innym języku.
