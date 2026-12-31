# Dev6 · Czy eksperci Qwen4 powtarzają te same funkcje?

**W pierwszym kroku po słowie `Hello` znaleźliśmy podobne neurony. Żadna z 143 360 sprawdzonych par nie była identyczna bitowo.** Próba zapisu wag jako wspólnej bazy i odwracalnych poprawek zwiększyła rozmiar o 1,62% względem [zapisu grupowego Dev6](grupy-25.md). Obie metody odtwarzają oryginał. Automatyczna zamiana neuronów pozostaje wyłączona.

## Co właściwie porównujemy?

Jeden neuron pośredni o numerze `h` w ekspercie SwiGLU wykonuje trzy operacje. Dla wektora aktywacji `x` można zapisać je w pseudokodzie.

```text
bramka  = SiLU(iloczyn_skalarny(gate[h], x))
wartość = iloczyn_skalarny(up[h], x)
wkład   = down[:, h] * (bramka * wartość)
```

W każdym z badanych ekspertów jest 512 takich neuronów. Po zsumowaniu ich wkładów otrzymujemy 2048 liczb. Przeniesienie wierszy `gate` i `up` wymaga równoczesnego przeniesienia kolumn `down`. Wspólna zmiana znaku w `up` i `down` znosi się w iloczynie. Bramka SiLU nie ma takiej symetrii. W arytmetyce FP32 zmiana kolejności dodawania może zmienić wynik całej sumy.

### Przykład z warstwy 39

W tej warstwie neuron **338 eksperta 230** był najlepszym kandydatem dla neuronu **132 eksperta 246** według wyniku na współrzędnych parzystych. Dopasowanie wymagało wspólnego odwrócenia znaków `up` i `down` w porównaniu wektorów. Numeracja zaczyna się od zera.

| Pomiar na niewykorzystanych współrzędnych nieparzystych | Podobieństwo cosinusowe |
|---|---:|
| Wiersze gate | 0,4958 |
| Wiersze up po uwzględnieniu znaku | 0,6141 |
| Kolumny down po uwzględnieniu znaku | 0,5175 |
| Średnia dla trzech ról | 0,5425 |
| Wkłady obu neuronów do wyjścia na GPU | 0,3157 |
| Wkład kontrolny sąsiedniego neuronu 339 wobec celu | −0,0144 |

W próbie na Intel Arc 130V obliczyliśmy wkłady dla 256 syntetycznych wektorów o 1024 współrzędnych. Zachowaliśmy tylko nieparzyste współrzędne wejścia i wyjścia. Po zastąpieniu neuronu celu neuronem bazy bez dodatkowego skalowania zmieniło się **261 632 z 262 144 wartości FP32**. Norma różnicy podzielona przez normę wkładu celu wyniosła 0,949. Ten przykład pokazuje, dlaczego samo podobieństwo kierunków wag nie wystarcza do zastępowania funkcji.

W każdej z 40 warstw wybraliśmy jedną parę o najwyższej ocenie na parzystych współrzędnych spośród siedmiu dopasowań. W 31 warstwach wkłady wybranej pary miały większe podobieństwo niż przy użyciu kolejnego neuronu bazy. Mediana wyniosła 0,0154 dla dopasowania i 0,00015 dla sąsiada. Największą wartość uzyskała opisana wyżej para z warstwy 39. Żadna z prób nie przypisuje neuronom konkretnego znaczenia językowego.

## Jak sprawdzaliśmy dopasowanie

Użyliśmy [lokalnego zapisu GGUF](eksperci-25.md) Qwen4-35B-A3B UD-Q4_K_XL. Z pierwszego kroku wzięliśmy po ośmiu ekspertów z każdej warstwy. Baza to zawsze pierwszy wybór routera. Porównaliśmy ją z pozostałymi siedmioma, łącznie 280 par ekspertów. To mniejsza próbka od ośmiu kroków użytych przy porównaniu metod zapisu. Pary w jednej warstwie współdzielą bazę.

[Algorytm](../tools/qwen4/align.py) normalizuje osobno każdą badaną część wektora. Dla każdej pary neuronów liczy na współrzędnych parzystych sumę podobieństwa `gate` i wartości bezwzględnej sumy podobieństw `up` oraz `down`. Znak tej ostatniej sumy wyznacza wspólny znak obu ról. Kolejno wybiera najlepszą wolną parę i usuwa oba neurony z dalszych wyborów. Jest to przypisanie zachłanne, bez gwarancji optimum globalnego.

Na współrzędnych nieparzystych oceniamy ustaloną mapę i znaki, bez ponownego dopasowania. Jako kontrolę losową przestawiamy parzyste współrzędne celu jednakowo dla `gate` i `up`, oddzielnie dla `down`, po czym wyznaczamy mapę od początku. Zostawiamy dane oceny bez zmian. Powtarzamy próbę z podziałem całymi blokami po 256 współrzędnych, żeby ograniczyć wpływ wspólnej skali kwantyzacji.

| Średnia z 280 par ekspertów | Parzyste / nieparzyste | Naprzemienne bloki po 256 |
|---|---:|---:|
| Wynik na części użytej do dopasowania | 0,06090 | 0,06095 |
| Wynik na odłożonej części | 0,01002 | 0,01011 |
| Bez dopasowania | 0,00128 | 0,00126 |
| Po przetasowaniu i ponownym dopasowaniu | 0,00128 | 0,00120 |
| Pary neuronów ze średnią na odłożonej części ≥ 0,5 | 6 | 5 |

Dla pierwszego podziału mediana między 280 parami ekspertów wyniosła 0,00576. Środkowa połowa wyników mieściła się między 0,00286 i 0,01249. Średnia w warstwie była wyższa od kontroli losowej we wszystkich 40 warstwach. Wszystkie sześć silniejszych par było w warstwie 39. Żadna pełna trójka ani pojedynczy wektor jednej roli nie powtórzyły się bitowo po uwzględnieniu dopasowania.

Dodatkowo dla pierwszych dwóch ekspertów każdej warstwy porównaliśmy po 256 neuronów przy tej samej liczbie kandydatów. Średnia pomiędzy ekspertami wyniosła 0,01088, a pomiędzy dwiema połowami jednego eksperta odpowiednio 0,03263 i 0,03097. Tylko w 3 z 40 warstw wynik między ekspertami przekroczył średnią obu porównań wewnętrznych. Dla tych 40 par i wszystkich 512 neuronów średnie wyniosły 0,01364 na podziale parzyste / nieparzyste, 0,01319 na dwóch połowach ciągłych i 0,01338 po losowym podziale. Dane są zgodne z występowaniem wspólnych kierunków w warstwie. Nie wykazują powtarzania identycznych funkcji między ekspertami.

## Koszt dokładnego odtworzenia

[Zapis poprawek](../tools/qwen4/rowdelta.py) porządkuje całe wiersze skwantyzowanej bazy według mapy celu. Dla `gate` i `up` wybiera krótszą z dwóch reprezentacji, pełny XOR lub maskę i XOR tylko zmienionych wierszy. Sprawdza SHA-256 bazy, kontenera i odtworzonego celu. Znaki służą wyłącznie do analizy podobieństwa. Nie zmieniamy skwantowanych kodów ani znaków przy zapisie. W macierzy `down` neurony są kolumnami wewnątrz bloków o współdzielonej skali, więc zapisujemy ją w dotychczasowym formacie.

| Zapis dla 320 ekspertów z kroku 0 | Bajty |
|---|---:|
| Oryginalne projekcje GGUF | 668 467 200 |
| Wybór metody Dev6 dla każdej grupy | 652 064 530 |
| Bazy gate/up po jednym zapisie oraz grupy down | 302 291 406 |
| 560 poprawek łącznie z mapami i nagłówkami | 360 317 440 |
| Łącznie bazy, down i poprawki | 662 608 846 |

Obie reprezentacje korzystają z tych samych zewnętrznych identyfikatorów ekspertów i nazw tensorów. Wliczyliśmy po 1024 B mapy w każdym z 560 pakietów, razem 573 440 B. Każdy z 512 wierszy zmienił się w każdej poprawce. **Zapis z poprawkami był dłuższy o 10 544 316 B**. Taki sam rozmiar otrzymaliśmy dla mapy dopasowanej, identycznościowej i losowej w tym samym formacie. Nawet pominięcie kosztu map i stałych nagłówków poprawek nie dałoby przewagi w żadnej warstwie. Odczyt poprawki dodatkowo wymaga dostępu do bazy.

## Kolejność obliczeń na Intel Arc

W warstwach 0, 8, 15, 20 i 39 porównaliśmy drugiego eksperta routera ze wzorcowym fragmentem ONNX. GGML niezależnie rozpakował oryginalne wagi, a AIM rozpakował odzyskane projekcje. Profile potwierdziły DirectML. Dla 16 syntetycznych pojedynczych kolumn na warstwę wzorzec wykonany ponownie w nowej sesji zachował wszystkie bity. Po odtworzeniu pierwotnego porządku **163 840 z 163 840 wyników FP32** było zgodnych. Zgadzały się też rozgrzewki i 320 par pomiarowych. Czasy wszystkich pięciu konfiguracji pozostały nierozstrzygnięte.

Pozostawienie permutacji podczas obliczeń zmieniło 123 185 z 163 840 wyników. Dodatkowa wspólna zmiana znaków `up` i `down` nie zmieniła kolejnych bitów. W osobnym teście mnożenia `down @ h` jednocześnie przestawiliśmy kolumny macierzy i współrzędne wektora. Wyniki dla ośmiu syntetycznych wektorów na warstwę pokazują wrażliwość sumowania FP32 na kolejność.

| Kolejność | Różne wartości na 81 920 przy wagach modelu | Różnice względem INT32 przy liczbach całkowitych |
|---|---:|---:|
| Powtórzenie oryginału | 0 | 0 |
| Według dopasowania | 61 869 | 0 |
| Odwrotna | 60 046 | 0 |
| Losowa | 61 562 | 0 |

Największa bezwzględna różnica w tej próbie była mniejsza niż 9 × 10⁻⁸. Dla liczb od −8 do 8 wszystkie sumy częściowe mieszczą się w zakresie dokładnie reprezentowalnym przez FP32. Wyniki dotyczą tych fragmentów i syntetycznych pobudzeń. Brakuje pełnego porównania Qwen4 ONNX pod względem czasu pierwszego tokenu, dalszej generacji i zajętości RAM.

## Odtworzenie próby

[Skrypt](../tools/qwen4/probe_alignment.py) wymaga przypiętej biblioteki GGML i zapisu dwóch kroków z Dev3. Dwa ostatnie polecenia wymagają środowiska DirectML. Wszystkie odczyty są lokalne. Należy użyć nowych nazw raportów.

```powershell
$proba = "dist/qwen4/run"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python tools/qwen4/probe_alignment.py $proba --workers 3 --output aligned-checks.json
python tools/qwen4/probe_alignment.py $proba --neurons --output aligned-neurons.json
python tools/qwen4/probe_alignment.py $proba --gpu --layers 0 8 15 20 39 --output aligned-arc-final.json
```

W trybie `--gpu` kod 1 oznacza, że nie potwierdzono poprawności, stabilności lub braku spowolnienia ścieżki odtworzonej. Celowo przestawione warianty służą tylko do diagnozy. Kod 2 oznacza błąd uruchomienia. Zakończenie analizy wag lub testu `--neurons` kodem 0 potwierdza wykonanie pomiaru. Żaden z tych testów nie włącza optymalizacji.
