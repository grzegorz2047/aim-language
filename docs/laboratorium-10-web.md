# Rysik w przeglądarce

Otwórz [Rysik na GitHub Pages](https://grzegorz2047.pl/aim-language/rysik.html) lub wybierz go w witrynie AIM. Poczekaj na pierwszy wynik. Zobaczysz strzałkę w prawo, siatkę pikseli i przygotowaną ikonę.

1. Kliknij **Wyczyść** i naszkicuj krzyżyk dwiema ukośnymi kreskami. Możesz używać myszy, palca lub rysika. Po podniesieniu pisaka model ponownie oceni wszystkie kreski.
2. Sprawdź, co pojawia się obok siatki. Pojedyncza linia może dać fałszywą odpowiedź. Dokończ znak lub kliknij **Cofnij**. Gdy model zwróci *Nie rozpoznano*, przycisk pobierania będzie nieaktywny.
3. Wypróbuj jeden z 12 wzorów pod płótnem. Zastąpi on bieżący szkic. Możesz go uzupełnić, cofnąć ostatnią zmianę lub wrócić do wcześniejszego szkicu. Historia przechowuje maksymalnie 48 zmian.
4. Wybierz kolor, sprawdź podgląd i kliknij **Pobierz SVG**. Plik zawiera jeden skalowalny kontur na przezroczystym tle. Do tworzenia całych plansz użyj [wersji na komputer](laboratorium-10.md).

Szkice pozostają w pamięci zakładki do jej odświeżenia. Strona wczytuje własne pliki, weryfikuje model [z katalogu](https://grzegorz2047.pl/aim-language/katalog.html#lab10/rysik.aim) i wykonuje go lokalnie w ONNX Runtime Web. JavaScript przygotowuje siatkę i rysuje ikonę odpowiadającą wynikowi. Te same obliczenia wykonuje się po wyborze wzoru i po odręcznym rysowaniu. Pokazywane ID jest kodem klasy. Nie mierzy pewności. Edycja wzoru nie zmienia wag.

## Sprawdzenie strony

Po przygotowaniu witryny w `dist/site` uruchom z katalogu projektu przy zainstalowanym Playwright i przeglądarce

```console
node site/check-rysik.mjs
node site/check-rysik.mjs --firefox
```

Opcja `--source` pobiera trzy pliki Rysika z katalogu `site` zamiast gotowej kopii. Test przechwytuje ruch przeglądarki i podaje wyłącznie lokalne pliki. Po pierwszym rozpoznaniu blokuje wszystkie kolejne żądania. Sprawdza 256 pikseli strzałki względem próbki katalogu, 12 odpowiedzi modelu, edycję i cofanie, odmowę dla litery L, odręczny plus, kolor i treść pobranego SVG oraz szerokości 1366, 768, 390 i 320 pikseli.
