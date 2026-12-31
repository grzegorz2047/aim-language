# Czy da się rozpoznać wystawcę z kilku wierszy faktury?

Własna próba wygląda obiecująco. W drugim zestawie z tekstem przypominającym wynik OCR
oba warianty zapytały użytkownika o **każdy dokument**. Pozostawiamy eksperyment
w AIM Lab. Nie włączamy automatycznego wyboru wystawcy.

## Powtórz próbę

W środowisku AIM, z katalogu repozytorium, uruchom oba zbiory i testy offline.

```console
python -X utf8 demos/naglowki18/naglowki.py --confirm-demo
python -X utf8 demos/naglowki18/naglowki.py --confirm-demo --separate --details
python -m unittest discover -s demos/naglowki18 -v
```

`--confirm-demo` tworzy w tymczasowym projekcie dwie fikcyjne zgody dla nazw „Alfa Druk”
i „Beta Papier”. Po pomiarze projekt znika. `--details` dodaje teksty, oczekiwane odpowiedzi,
wyniki przed i po zmianie oraz dosłowny cytat, jeśli rozpoznano pole. Zakres `span` liczy
bajty UTF-8 w całym oryginale od początku cytatu włącznie do końca wyłącznie.

## Wynik

| Próba i wariant | Trafny wybór | Błędna propozycja | Potrzebne pytanie | Zbędne pytanie |
|---|---:|---:|---:|---:|
| 52 własne, projekt AIM | 1 | 0 | 36 | 15 |
| 52 własne, projekt z czytnikiem nagłówka | 12 | 0 | 36 | 4 |
| 20 dodatkowych, projekt AIM | 0 | 0 | 12 | 8 |
| 20 dodatkowych, projekt z czytnikiem nagłówka | 0 | 0 | 12 | 8 |

Wyniki w JSON to odpowiednio `correct`, `wrong`, `needed`, `missed`.
Odmowa `ASK` jest prawidłowa przy korekcie, sprzecznej roli i niepełnej lub innej nazwie.
Zbiory zawierają odpowiednio po 12 i po 4 przypadki każdej z tych trzech grup.

- [52 przykłady](proby.jsonl) przygotował autor reguł. To kontrola regresji. Cztery jasne
  nagłówki pozostały nierozpoznane ze względu na dodatkowe pole daty, inny tytuł,
  alfanumeryczny numer lub nabywcę spoza listy.
- [20 kolejnych przykładów](oddzielne.jsonl) utworzył drugi agent w oddzielnym kontekście
  bez czytania kodu i pierwszych danych. Wyniki oceniono po zamrożeniu czytnika.
  We wszystkich ośmiu jasnych przypadkach reguły odrzuciły układ przed przekazaniem nazwy
  do modelu. Przeszkadzały m.in. numery z literami, daty, dodatkowe pola i inne separatory.
  Nie dostrajaliśmy reguł po obejrzeniu tych przykładów. Dla przyszłych zmian to już znane dane.

To teksty syntetyczne. Nie uruchamialiśmy OCR na zdjęciach ani testu z ludźmi.
Zerowa liczba błędnych propozycji przy zerze propozycji nic nie mówi o ich trafności.

## Co się zmienia

Oba warianty używają tego samego `Project.predict_many(..., source="document")`
z [projektu AIM](../../aim_lang/learn/project.py) i aktywnych zgód. Wariant podstawowy dostaje
cały tekst. Eksperymentalny [czytnik](naglowki.py) w Pythonie najpierw sprawdza,
czy **całość** mieści się w jednym z dopuszczonych układów.

```text
Rachunek 78
Sprzedawca: Beta Papier
Kupujący: Łąka Meble
```

Czytnik dopuszcza 2–5 niepustych wierszy, do 1024 znaków, opcjonalny tytuł z numerem,
dokładnie jednego wystawcę lub sprzedawcę i opcjonalnie jednego innego nabywcę.
Nazwa może być w kolejnej linii. Dopuszczone nazwy nabywców to Alfa Druk, Beta Papier
i Łąka Meble. Nieznany wiersz, dodatkowa rola albo powtórzenie pola wywołują pytanie.
Przykład powyżej daje do oceny „Wystawca: Beta Papier”. Dopisanie na końcu
wiersza „Korekta” blokuje cały nagłówek.

Dopiero model AIM przypisuje nazwie symbol. Test zamienia wartości obu zgód i sprawdza,
czy wynik także się zamienił. Kolejna próba sprawdza zachowanie przed aktywacją, po aktywacji
i po obu cofnięciach z ponownym otwarciem projektu. Żadna propozycja nie upoważnia do działania.

**Następny eksperyment.** Pokazać użytkownikowi podświetlone pola z zachowaniem całego
dokumentu. Sprawdzić na świeżych danych, czy potwierdzenie lub poprawienie wskazanego
pola zajmuje mniej czasu niż ręczne wskazanie wystawcy. Mierzyć też odsetek prób,
w których czytnik w ogóle zdołał wskazać pole.
