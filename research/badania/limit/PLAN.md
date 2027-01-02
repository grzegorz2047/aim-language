> **ODŁOŻONY 2026-12-30.** Użytkownikowi chodziło o kompresję, a nie o doczytywanie z dysku. Aktualny zarys: `aim/dist/claude-zmiesci/PLAN.md`.

# Próba z małym limitem pamięci: SmolLM2 z wagami doczytywanymi z dysku

Plan z 2026-12-30. Wymaga zgody użytkownika wklejonej w sesji Codexa. Etap badawczy na osobnej lokalnej gałęzi, bez `main` i **bez pobierania modeli**. Zaczyna się dopiero po przeglądzie „Trybu SYCL na życzenie” przez Claude. Numer nada Codex.

## Pytanie
Czy model odpowiada bitowo tak samo, gdy większość wag warstw nie mieści się w przydzielonej pamięci? Ile to kosztuje i czy z tej próby da się przewidzieć szybkość modelu większego niż pamięć laptopa?

## Co wiadomo
- Wagi projekcji: 210 macierzy, 154,6 MiB, 30 warstw po około 5,15 MiB. Tabela słownika: 54 MiB, używana przy każdym tokenie. Zostaje w pamięci poza limitem.
- Prefill liczy całe wejście warstwa po warstwie (`batch46::prefill`), więc na całe wejście wystarcza jeden przebieg przez wagi. Dekodowanie potrzebuje jednego przebiegu na token.
- Zadania w karcie wskazują wagi przez `weights + job.base`. Wagi na karcie są po wczytaniu przestawiane (`configure(4,1)`, podział kolumn `down`), więc bajty z `tiles.aiproj` **nie są** tymi, których używa karta.
- Kolejka jest `in_order`. Kopiowanie dodane do niej nie nałoży się na obliczenia.
- **Dyski nie są równe.** Odczyt z pominięciem pamięci podręcznej, porcje 5,25 MiB, pojedynczo (Claude, 2026-12-30): E: to karta pamięci w czytniku, 95 MB/s. C: to SSD NVMe, 1,0–1,3 GB/s średnio, mediana porcji około 1,7 GB/s. Na C: jest około 9 GB wolnego miejsca. Laptop ma 15,6 GiB RAM.

## Krok 1: plik i pamięć
1. Nowa gałąź od przejrzanego commitu trybu. Sam tryb i jego pliki bez zmian.
2. Plik roboczy z wagami w układzie, którego używa karta po `configure`. Warstwa zaczyna się na granicy 4096 bajtów, żeby dało się czytać z pominięciem pamięci podręcznej. Złączone macierze bez dopełnień muszą dać znaną sumę odczytu z karty `ca9c0c3a…`. Plik około 155 MiB, w nowym katalogu na C:, usuwany po próbie.
3. **Miejsce na 10 warstw:** 8 stałych, rozłożonych równomiernie, i 2 obrotowe. Pozostałe 22 warstwy przechodzą przez miejsca obrotowe. Pamięć typu LRU nic by nie dała, bo warstwy są używane po kolei.
4. Licznik przydzielonych bajtów na wagi. Limit to dziesięć razy największa warstwa. Próba przydziału ponad limit kończy program błędem. Bufory pośrednie w RAM liczyć i podać osobno.

## Krok 2: dwa sposoby
- **Prosty:** wczytaj warstwę, skopiuj, policz, następna.
- **Z wyprzedzeniem:** jedna warstwa się liczy, następna wczytuje do drugiego miejsca. Miejsce wolno nadpisać dopiero po zakończeniu obliczeń, które z niego korzystają.

Jądra i kolejność działań bez zmian. Zmienia się tylko adres wag.

**Bezpieczeństwo danych:** pełna suma pliku przed startem, uchwyt z zakazem zapisu i usuwania, sprawdzenie długości każdego odczytu. Błąd lub krótszy odczyt oznacza brak odpowiedzi. W trybie audytu suma każdej wczytanej warstwy.

## Krok 3: testy bez karty
- kolejność warstw i miejsc dla prefill i wielu tokenów, w tym przejście z warstwy 30 do 1,
- miejsce nie jest nadpisywane, dopóki jest używane,
- limit: dziesięć warstw przechodzi, próba jedenastej kończy się błędem,
- krótki odczyt, zmieniony bajt, brak pliku, błąd w połowie tokenu,
- plik roboczy z niewyrównaną warstwą lub inną kolejnością jest odrzucany.

## Krok 4: zgodność na karcie
- 109 przypadków jak dotąd, sposobem z wyprzedzeniem i zwykłym odczytem, żeby skrócić czas. Porównanie bitowe tokenów, logitów, KV i pełnego prefill.
- 8 z tych przypadków także z odczytem bez pamięci podręcznej i 8 sposobem prostym. Długości 1, 2, 16, 17, 32, 33, 200 i 255.

## Krok 5: pomiar
Świeże procesy, wejścia 32 i 200, 56 kroków, po trzy na wariant, na zmianę:

| Wariant | Wagi | Odczyt |
|---|---|---|
| P | wszystkie w pamięci | brak |
| S | limit, sposób prosty | C:, bez pamięci podręcznej |
| W | limit, z wyprzedzeniem | C:, bez pamięci podręcznej |
| K | limit, z wyprzedzeniem | C:, zwykły |

Do tego jeden proces W z plikiem na E:, 8 kroków, bo druga szybkość dysku sprawdza, czy wzór działa.

W każdym procesie podać: czas tokenu, TTFT, bajty odczytane na token, czas czekania na dysk, szczyt RAM i commit, pamięć karty, licznik wag. Przed serią i po niej zmierzyć sam odczyt tego samego pliku tymi samymi porcjami.

**Narzut** = czas tokenu − bajty na token / zmierzona szybkość samego odczytu. Wynik opisowy, bez testu statystycznego. Zapisać obciążenie CPU, niczego nie odrzucać. Całość najwyżej 20 minut na karcie.

## Ocena, ustalona przed pomiarem
- **Mechanizm działa:** 109/109, limit nieprzekroczony i pamięć karty niższa niż w P o co najmniej 90 MiB.
- **Da się przewidywać:** czas tokenu w W różni się od wzoru o najwyżej 25% na C: i na E:.
- **Zatrzymać się i zapytać:** różnica bitowa, przekroczony limit, błąd odczytu bez zgłoszenia, mniej niż 2 GB wolnego miejsca na C:.

Próba może wypaść dobrze, nawet jeśli W jest dużo wolniejszy od P. Tego się spodziewamy.

## Raport
Wynik, wzór i ostrożne przeliczenie na model 20 GB, osobno dla C: i E:. Zaznaczyć, że jądra są napisane pod SmolLM2, a próba nie dowodzi działania innego modelu.

## Prognozy
| Co | Prognoza | Pewność |
|---|---|---|
| 109/109 | tak | 90% |
| Odczyt na token | 113 MiB | 95% |
| Szybkość W z C: | 8–25 tok/s, P około 125 | 75% |
| Szybkość W z E: | 0,7–0,9 tok/s | 85% |
| Pamięć karty w W | 285–305 MiB, P 396 | 75% |

## Granice
Bez `main`, wypychania, tagu, wydania, wdrożenia i pobierania. Domyślny ONNX i nowy tryb bez zmian. Cisza na busie przed pracą na karcie. Po commicie przegląd Claude.
