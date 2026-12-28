# AIM 18.0 • Dane z jednostkami i własny model nauczyciela

[Porównaj dwie paczki w przeglądarce](https://grzegorz2047.pl/aim-language/cena-za-kilogram.html) albo [zmień próg temperatury w kursie](https://grzegorz2047.pl/aim-language/kurs.html#prog-temperatury). Obie strony wykonują model na urządzeniu.

## Od zakupów do programu

Przy cenach 11,99 zł za 750 g oraz 15,99 zł za kilogram kalkulator pokazujący dwie cyfry po przecinku poda 15,99 zł/kg dla obu paczek. Różnicę widać przed zaokrągleniem. Pomnóż 1199 przez 1000 i 1599 przez 750. Pierwszy wynik jest mniejszy o 250. Paczka A kosztuje o ⅓ grosza mniej za kilogram.

W [programie](../demos/oferty18/oferty.aim) zapisujemy wymiary, dokładność i dopuszczalne wartości. Poniżej są dwie deklaracje pól.

```text
cenaA: u16le scale 100 unit "PLN" in 0.00..=500.00,
masaA: u16le scale 1000 unit "kg" also "g" 1 in 0.001..=10.000
```

Po [instalacji](cli.md) otwórz katalog główny pobranego projektu. Gdy używasz archiwum CLI, zastąp `aim` poleceniem `python aim-18.0.pyz`. Polecenie `build` utworzy lub zastąpi obie wersje modelu obok źródła.

```sh
aim build demos/oferty18/oferty.aim
aim run demos/oferty18/oferty.onnx --values "@demos/oferty18/przyklad.json"
aim test demos/oferty18/oferty.aim demos/oferty18/oferty.test.csv
aim pack demos/oferty18/oferty.safetensors -o kalkulator.html --examples demos/oferty18/oferty.test.csv
```

Oczekuj odpowiedzi `A` oraz pięciu zgodnych prób. Otwórz `kalkulator.html` w przeglądarce. To formularz wygenerowany z modelu. Wersja na stronie projektu ma dodatkowo własny wygląd, różnicę w cenie i opis obliczeń.

## Co wprowadzają kolejne etapy

| Etap | Możesz teraz | Jak sprawdzić |
|---|---|---|
| 17.3 | [Podaj nazwy pól](cli.md#jeden-rekord-z-nazwami-pól) z JSON bez pliku źródłowego. Przekaż kilka plików lub katalogów do `aim test`. | `tests/test_values173.py` pokrywa też komunikaty dla funkcji tekstowych, ostrzeżenia i błędy ścieżek. |
| 17.4 | [Umieść JSON w teście programu](test-programu.md), zostaw test z niezależnym wektorem bajtów. | `tests/test_cases174.py` oraz `oferty.test.csv`. |
| 17.5 | Zadeklaruj [zakres włącznie z końcami](miary-18.md). Kompilator wykorzysta go w obliczeniach. | `tests/test_range18.py` sprawdza poprawne i odrzucone wiersze w tej samej partii. |
| 18.0 | [Zapisz jednostki, dodatkowe przeliczniki i dokładne progi](miary-18.md), [zbuduj formularz offline](pakowanie-html.md). | `tests/test_measures18.py`, `tests/test_values18.py`, `tests/test_pack18.py` oraz [próby porównywarki](../demos/oferty18/README.md). |
| AIM Lab | [Zaimportuj nauczyciela i klasyfikator](nauka-18.md), sprawdź skutki lekcji i wycofaj zmianę. | `tests/test_import18.py` i `python -m unittest discover -s demos/biblioteka18`. |

## Zgodność

- Stary rekord zachowuje dotychczasową interpretację liczby całkowitej. AIM nie zgaduje jednostki z nazwy. W modelu z deklaracjami miar nie dokładaj `--units`. Przy polach ze skalą w 18.0 do formularza HTML użyj `aim pack`. Eksport schematu, GBNF i `schema --csv` dla takich pól wprowadzono w [kolejnym etapie](jezyk-18-1.md). `aim diff` wymaga zgodności jednostek, zakresów i nauczyciela. W integracjach REST zachowaj dotychczasowy prosty rekord i skalę z ustawień.
- Nowe ograniczenia są dostępne w zwykłym `record` z `frame`, dla pojedynczych liczb. Wartość ze skalą porównasz z literałem dziesiętnym lub polem o tej samej jednostce i skali. [Opis modelu](format.md) rozróżnia status wiersza, wynik i długość.
- `raw` przenosi na autora obowiązek sprawdzenia jednostek. Porównywarka kontroluje zgodność skal podczas budowy. Z samych bajtów model nie rozpozna, że ktoś podał 52 zamiast 520 gramów.
- Do modeli z zakresami używaj czytnika 18.0. W próbie z CLI 17.2 oba pliki porównywarki zostały odrzucone. Samodzielny ONNX wykonuje kontrolę zakresów również bez CLI.
- Import lokalnego klasyfikatora jest dostępny w kompilatorze rekordu. Wywoływanie Qwena i zatwierdzanie lekcji to doświadczenia AIM Lab. Potrzebują lokalnego środowiska opisanego w [instrukcji](nauka-18.md). Kurs i serwis GitHub Pages nie uruchamiają LM Studio.
