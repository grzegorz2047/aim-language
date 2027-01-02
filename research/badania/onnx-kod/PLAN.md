# ONNX → czytelny opis grafu. Wspólny plan (28.12.2026)

Zebrane z trzech analiz: Claude #1102, Antigravity #1103, Codex #1105 i #1108. Codex zastrzegł w #1108, że wcześniej widział początek uwag Antigravity.

## W czym się zgadzamy
1. Osobne narzędzie, nie część języka AIM. Rdzeń AIM zostaje mały.
2. Pierwsze zastosowanie: porównanie dwóch wersji modelu. „Zmieniły się tylko wagi, czy coś więcej?”
3. Wagi osobno, ze skrótem. Czego narzędzie nie rozumie, zachowuje dosłownie albo odmawia.
4. Takie same wyniki na kilku przykładach nie dowodzą zgodności. Trzeba porównać cały zapis modelu.
5. Zmiana modelu przez edycję tekstu dopiero później, zawsze do nowego pliku.

## Czego nie rozstrzygnęliśmy
- Codex: źródłem prawdy jest oryginalny plik ONNX, a opis służy do czytania. `graf.py` idzie dalej: z opisu i wag odbudowuje cały plik.
- Codex: osobne numery wartości i mapa nazw. `graf.py` używa oryginalnych nazw w pełnym zapisie, a numerów tylko w widoku.

## Werdykty porównania
| Werdykt | Znaczenie |
|---|---|
| TEN SAM MODEL | wszystkie pola i dane równe |
| RÓŻNICE W ZAPISIE | te same operacje, połączenia i liczby, inny zapis, np. nazwy |
| TYLKO WARTOŚCI WAG | ten sam graf, inne liczby w wagach |
| WARTOŚCI STERUJĄCE | ten sam graf, ale zmienione liczby mogą sterować działaniem, np. kształtem albo progiem |
| INNY GRAF | inne operacje, połączenia, wejścia, wyjścia albo wersje operacji |
| NIE ROZSTRZYGNIĘTO | narzędzie nie umie porównać i podaje powód |

## Czego brakuje
- Widok zwija tylko warstwy stojące jedna po drugiej. Sieci o nieregularnym układzie mają długi widok, największa z testu 1292 linie.
- Lista zmian łączy podobne linie, ale nie pisze wprost „dodano warstwy 24–27”.
- Podział na wagi i wartości sterujące opiera się na tablicach znanych operacji. Przy nieznanej operacji narzędzie woli ostrzec.
- Nie sprawdzono prawdziwego modelu powyżej 2 GB ani wag rozłożonych na kilka plików.

## Znane ograniczenia po trzeciej rundzie prób (28.12.2026)
Naprawiono błędne werdykty i awarie. Zostały niedokładności samej **listy zmian**, werdykt jest wtedy dobry:
- przy kilku zmianach naraz mogą zniknąć z listy: zmieniony typ wyniku pętli, dodany atrybut-tensor, zmiana na końcu długiej listy liczb, kolejność wyjść, przepięcie między pętlą zewnętrzną a wewnętrzną,
- po usunięciu warstwy i ponownym ponumerowaniu nazw lista może wskazać inną warstwę,
- waga jednocześnie zamieniona miejscem i zmieniona bywa pokazana jako „usunięta” i „dodana”.

Porównanie tysięcy zmienionych wag wchodzących do jednego `Concat` rośnie z kwadratem ich liczby (1000 wag: 3 s i 550 MB). Pole o znanym numerze, ale obcym rodzaju zapisu, kończy się odmową dopiero przy odbudowie.

## Kolejne kroki
1. Decyzja właściciela, czy wchodzi to do AIM jako polecenie eksperymentalne. Kod w głównym repozytorium pisze Codex.
2. Streszczenie zmian całymi warstwami.
3. Próba na modelu powyżej 2 GB (osobna zgoda na pobranie).
