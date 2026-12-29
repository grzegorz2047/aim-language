# Pokolenia AIM w przeglądarce

Pobierz [pokolenia.html](pokolenia.html) i otwórz plik w przeglądarce obsługującej JavaScript oraz WebAssembly. Cały pokaz działa offline w tej karcie. Nie otwiera projektu użytkownika i niczego w nim nie zmienia.

## Sprawdź zmianę w minutę

1. Dla zamówienia **0, 4, 2** mamy cztery paczki typu B i dwie typu C. Pakowanie w fikcyjnym magazynie trwa 20 minut, więc przekracza limit 15 minut. N0 przewiduje spakowanie na czas, a N1 i N2 poprawnie odpowiadają „Nie”.
2. Wybierz **Wyjątek · 0, 4, 3**. Mimo dodatkowej paczki symulator wskazuje 14 minut. Każda wersja trafnie odpowiada „Tak”. Sprawdzenie proponowanej zmiany ochroniło tę decyzję.
3. Wróć do **Poprawka · 0, 4, 2** i kliknij **Cofnij obie poprawki**. Pozostałe modele są nadal widoczne dla porównania. Aktywna odpowiedź wraca do „Tak”. Wycofanie pierwszej zmiany usuwa również zależne drugie pokolenie. **Powtórz pokaz z N2** wznawia demonstrację.
4. Dobierz własne liczby paczek A, B i C od 0 do 6. Potrzeba przynajmniej jednej paczki. Możesz też rozwinąć listę pod wynikami i wybrać **Błąd N2**, aby sprawdzić, gdzie nadal występują pomyłki.

| Wersja | Proponowane zmiany | Zatwierdzone zmiany względem poprzedniej wersji | Błędy na 342 |
|---|---:|---:|---:|
| N0 | — | — | 66 |
| N1 | 26 | 25 | 41 |
| N2 | 24 | 23 | 18 |

Wyniki dotyczą wyłącznie warunku spakowania w ciągu 15 minut i tego samego symulatora, który służył do weryfikacji propozycji. Nie oceniają trafności prognozy liczby minut ani działania w innym magazynie.

## Odtwarzanie

Uruchom w katalogu głównym AIM.

```console
python -B demos/ewolucja/wykres.py
python -B demos/ewolucja/test_wykres.py
python -B demos/ewolucja/wykres.py --output dist/pages-catalog/pokolenia.html
```

[Budowa](wykres.py) używa API `Project` w usuwanym katalogu. Zgody demonstracyjne dotyczą wyłącznie utworzonego w nim symulatora. Budowa eksportuje trzy kolejne wersje, otwiera ich `deadline.safetensors` i kompiluje je do modułów Wasm. Na koniec weryfikuje powrót do N0. Do HTML trafiają tylko moduły, lekcje, zbiorcze liczby i czasy z symulatora. Przeglądarka sama wykonuje wszystkie trzy wersje i porównuje odpowiedzi z pomiarami. Przycisk cofnięcia przełącza aktywny wynik w demonstracji. Test Python sprawdza powtarzalność pliku, a przy dostępnym Node.js wykonuje wszystkie 1026 decyzji w Wasm.
