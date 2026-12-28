# Które opakowanie ma niższą cenę za kilogram?

[Uruchom aplikację](https://grzegorz2047.pl/aim-language/cena-za-kilogram.html). Wpisz cenę z półki i masę netto obu paczek. Przy zmianie jednostki w tej aplikacji liczba w polu pozostaje taka sama. Sprawdź podsumowanie w gramach. Możesz zapisać stronę jako sam plik HTML i korzystać z niej offline.

| Próba | Oczekiwany wynik |
|---|---|
| 11,99 zł za 750 g i 15,99 zł za 1 kg | A, pomimo identycznego zaokrąglenia |
| 7,99 zł za 500 g i 8,29 zł za 0,52 kg lub 520 g | B za kilogram, A przy kasie |
| 7,99 zł za 500 g i 15,98 zł za 1 kg | Remis |
| Masa zerowa, część grama albo cena powyżej 500 zł | Komunikat przy polu i brak rekomendacji |

[Program AIM](oferty.aim) porównuje iloczyny bez dzielenia. Oblicza na całkowitych groszach i gramach. Największy iloczyn to 50 000 × 10 000. Strona odczytuje przeliczniki z modelu. Do wyświetlania zaokrągla dopiero wynik. Stosuje polski przecinek lub kropkę. [JSON dla CLI](przyklad.json) używa kropki i wymaga nazwy jednostki.

## Powtórzenie z katalogu projektu

```sh
aim test demos/oferty18/oferty.aim demos/oferty18/oferty.test.csv
python -m unittest discover -s demos/oferty18
python demos/oferty18/build.py --output dist/oferty.html
python demos/oferty18/verify_wasm.py dist/oferty.html
node demos/oferty18/check.mjs dist/oferty.html
```

Ostatnie dwie próby wymagają Node.js. Do testu strony zainstaluj zależności w `site` poleceniami `npm ci` i `npx playwright install chromium firefox`. Test otwiera plik offline przy szerokościach 320–1080 px.

W 7145 próbach każdy silnik porównujemy z niezależnym wynikiem z ułamków zwykłych w Pythonie. 1264 pary mieszczą się w zakresie, 5881 należy odrzucić. Testy obejmują poprzedni wynik w pamięci, zamianę stron i oferty bliskie remisu. Osobny test zmienia skalę tylko jednego pola i sprawdza, czy budowa aplikacji zostanie przerwana. Testy przeglądarek nie mierzą wygody na fizycznym telefonie.

[Instrukcja, jak zmodyfikować i spakować program](../../docs/aim-18.md)
