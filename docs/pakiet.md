# AIM 7.7 • Spakuj program do pracy bez źródeł

Po instalacji kompilatora przejdź do katalogu projektu. Wybierz niewykorzystaną nazwę katalogu.

```sh
aim bundle examples/hello.aim dist/powitanie
aim inspect dist/powitanie
aim run dist/powitanie/model.onnx
aim run dist/powitanie/model.safetensors
```

Oba polecenia wykonania wypiszą `hello world`. Własny model zapakujesz tak samo. Działają m.in. zwykłe programy, frame, record, decide, raster, pipeline, gotowy plan i [batch](partie-7.md). Dla osobnej deklaracji text użyj komendy treningu modelu tekstowego.

Przenieś cały katalog. Manifest wymienia typy, nazwy i kształty wejść oraz wyjść ONNX, rozmiary i skróty SHA-256 obu modeli. `aim inspect KATALOG` odczytuje opis, sprawdza pliki i graf bez uruchamiania obliczeń. Brak pliku, zmieniona wersja lub błędny port przerywa sprawdzenie. Przy błędzie skopiuj ponownie komplet z zaufanego miejsca. Manifest wykrywa niespójność, ale osoba, która zmieniła wszystkie pliki, może też podmienić manifest.

Plik ONNX zawiera graf i wagi. Do wykonania wystarczy zgodny ONNX Runtime. SafeTensors wymaga wykonawcy AIM. Dla obu wariantów potrzebne jest przygotowanie danych zgodne z interfejsem programu. Paczka nie zawiera instalatora, zdjęć, zbioru uczącego ani interfejsu graficznego. Przed przekazaniem modelu innej osobie sprawdź, jakie informacje zawierają wagi i metadane. Testy przenoszenia i błędów uruchom poleceniem `python -m unittest tests.test_bundle`.
