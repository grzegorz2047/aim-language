# Dwie drukarki. Podgląd wyniku planowania

Otwórz [view.html](../examples/planning/view.html) z folderu `examples/planning` w przeglądarce z włączonym JavaScriptem. Wystarczy sam plik. Strona działa lokalnie bez serwera i nie wysyła danych do sieci.

Na początek wybierz jeden z pięciu przykładów. Zobaczysz m.in. dwie odpowiedzi dla tej samej kolejki `3, 3, 4` i terminu 5 minut. W trybie szybkim AIM zwrócił `UNKNOWN`. W trybie dokładnym rozstrzygnął, że termin jest niewykonalny.

## Wczytaj własny wynik

W katalogu repozytorium z gotowym modelem planowania wykonaj polecenie.

```powershell
python aim.py run examples/planning/shop.onnx --jobs 3 3 2 2 2 --json
```

Skopiuj zwrócony obiekt JSON do pola **Wklej JSON**. Strona odświeży widok automatycznie. Możesz też zapisać odpowiedź do pliku UTF-8 i użyć przycisku **Wczytaj plik JSON**. W PowerShell można to zrobić jednym poleceniem.

```powershell
python aim.py run examples/planning/shop.onnx --jobs 3 3 2 2 2 --json | Set-Content -Encoding utf8 plan.json
```

Plik może mieć do 64 KiB. Pole tekstowe przyjmuje do 65 536 znaków. Odświeżenie strony przywraca pierwszy przykład. Chcąc zachować wynik, zapisz JSON albo wybierz **Drukuj plan** i drukarkę PDF.

## Odczytaj wykres

- **OPTIMAL** oznacza, że AIM potwierdził przydział. Obie drukarki startują od minuty 0. Kolory pokazują czas kolejnych prac, a kreskowanie oznacza czas wolny przed zakończeniem partii. Pełną listę, w tym krótkie prace bez miejsca na podpis, znajdziesz w tabeli.
- **UNKNOWN** oznacza brak rozstrzygnięcia. Sprawdź tę samą kolejkę i termin modelem `exact` albo `reference`.
- **INFEASIBLE** oznacza, że według AIM nie da się dotrzymać terminu. Zmień termin i ponownie uruchom planistę.
- **Pusta kolejka** to prawidłowy wynik z zerowym czasem. Przy braku potwierdzonego rozwiązania pole czasu pokazuje kreskę.

Zlecenia na ekranie są ponumerowane od 1. Pierwszej pracy odpowiada bit 0 maski i indeks 0 w tablicach `jobs_a` oraz `jobs_b`. Dla czasów `3, 3, 2, 2, 2` maska 28 przypisuje prace nr 3, 4 i 5 do A. Maska 3 zamienia drukarki miejscami. W obu przypadkach partia trwa 6 minut.

Strona odczytuje wyłącznie przydział zapisany w JSON. Sprawdza status, zakresy, zgodność obciążeń, terminu i opcjonalnych indeksów z maską. Przy błędach usuwa poprzedni wykres i wskazuje problem. Nie szuka podziału, nie potwierdza optymalności i nie sprawdza dowodu niewykonalności. Zmiany czasu lub listy zleceń wprowadź w poleceniu AIM.

## Testy

Uruchom `python -m unittest discover -s tests -p "test_plan_view.py" -v`. Testy kodu strony korzystają z lokalnego Node.js. Porównanie pięciu gotowych przykładów z rzeczywistym planistą wymaga także modułu `aim_lang.planning.graph`. Do oglądania strony nie potrzeba żadnego z tych narzędzi.
