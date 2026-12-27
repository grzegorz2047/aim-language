# AIM 9.1 • Skąd wzięła się wartość

Zapisz wynik z oryginalnego dokumentu w UTF-8. Przykład w powłoce z przekierowaniem UTF-8 odczytuje powrót z Torunia.

```sh
aim evidence examples/roadmap10/wyjazdy.tsv --field powrot --row 3
aim evidence examples/roadmap10/wyjazdy.tsv --field powrot --row 3 --json > dowod.json
aim evidence examples/roadmap10/wyjazdy.tsv --field powrot --row 3 --verify dowod.json
```

Powinieneś zobaczyć „6 lipca o 18:05”. W TSV pierwszy wiersz zawiera unikatowe nagłówki, a każde pole mieści się w jednym wierszu. Bez `--row` program szuka jednej linii z nazwą i separatorem `:` lub `=`. Puste lub wielokrotne wystąpienie etykiety wymaga decyzji użytkownika. Przy zmianie nawet jednego bajtu dokumentu pobierz nowy dowód. Cytat w JSON może zawierać prywatne dane.

W Pythonie użyj `Document(nazwa, bajty).tsv("powrot", 3)` albo `.label("Opłata")`. Rekord przechowuje nazwę, SHA-256 wersji, pole, cytat i zakres bajtów UTF-8 z wyłącznym końcem. Wiersz, strona i kolumna zaczynają się od 1. Podział strony oznacza znak form feed. CRLF jest pojedynczym końcem wiersza. Zachowaj oryginalne bajty i wyświetlaj `d.raw[p.start:p.end].decode()` dla dowodu `p`. Gdy pokazujesz tekst po normalizacji, wylicz pozycje w oryginale przed zmianą.

`p.verify(d, field="powrot", value=wartość)` ponawia odczyt i sprawdza rolę, wersję, cytat i pochodzenie. Aplikacja sama wskazuje oczekiwane pole, wersję dokumentu i kanał danych. Dowód położenia nie gwarantuje prawdziwości wypowiedzi. Tekst z dokumentu nie upoważnia do zmiany profilu. `capture` zapisuje też dowolny fragment dla adapterów. Taki fragment wymaga własnej weryfikacji roli i nie przejdzie automatycznej weryfikacji etykiety.

Testy uruchom przez `python -m unittest discover -s tests -p test_evidence.py`.
