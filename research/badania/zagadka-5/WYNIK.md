# Piąta próba zagadki: czy same znaczniki psują kopiowanie

**Wniosek programu: o znacznikach nic nie wynika.** Reakcja neuronów 90 i 430 z L2.MLP psuje kopiowanie także wtedy, gdy wpiszemy ją do modelu bez dopisku: daje 57% zwykłej szkody. Równie długa zmiana w każdym z 16 innych kierunków szkodzi jednak jeszcze bardziej. Nie pokazaliśmy więc, że kierunek znacznika szkodzi bardziej niż inne.

Jeden bieg SmolLM2-135M-Instruct w chmurze, 2027-01-02, 64 nowe teksty z losowych słów, 36 warunków, 277 s. Plan, program i zdania wniosków zamroziłem przed biegiem ([PLAN.md](PLAN.md), [ZAMROZENIE.txt](ZAMROZENIE.txt)). Kontrole rachunku przeszły. Bez powtórki. Pełny zapis: [wynik/zagadka5.log](wynik/zagadka5.log).

„Dopisek” to to, co głowice L2.H3 i L2.H8 dokładają do słów poza pierwszym miejscem. „Udział” to szkoda z wpisanej zmiany podzielona przez szkodę z dopisku. W nawiasie przedział 95%.

## Werdykty z planu

Szkoda z dopisku: 2,87 [2,34; 3,42], próg 1,0. Warunek wstępny spełniony.

| Co wpisane bez dopisku | Werdykt | Udział | Czy liczy się kierunek |
|---|---|---|---|
| reakcja pary 90 i 430 | **wystarcza** | 0,565 [0,523; 0,614] | **nieswoiste** |
| sam znacznik z tej reakcji | **wystarcza** | 0,741 [0,702; 0,782] | **nierozstrzygnięte** |
| reakcja pary z innego tekstu | **nierozstrzygnięte** | 0,496 [0,432; 0,567] | nie pytaliśmy |
| kontrola: kierunki innych neuronów | | 1,482 [1,374; 1,622] | |
| kontrola: kierunki losowe | | 1,452 [1,345; 1,589] | |

„Wystarcza” znaczy tylko „co najmniej połowa szkody”. Najsłabsza z 16 kontroli dała 1,010, najmocniejsza 2,100. Dla samego znacznika plan nie pozwalał na werdykt „nieswoiste”, bo kontrole są od niego trochę dłuższe.

## Co wiadomo

1. **Reakcja pary jest potrzebna, gdy reszta sieci działa swobodnie.** Gdy przy dopisku ją zatrzymać, szkoda średnio znika: 1,038 [1,009; 1,072]. W czwartej próbie, na innych tekstach, było 1,036. Przy zatrzymanych MLP warstw 2–15 para też tam nie reagowała, a zostawało około 61% szkody.
2. **Ta sama reakcja szkodzi też bez dopisku**, choć słabiej niż dopisek: 0,565.
3. **Kierunek reakcji pary nie jest wyjątkowo szkodliwy.** W 16 sprawdzonych kierunkach równie długa zmiana szkodziła bardziej niż ta reakcja. Dla samego znacznika pytanie o kierunek zostaje nierozstrzygnięte.

## Poprawka do wcześniejszego tropu

Po czwartej próbie szkoda szła w parze ze znacznikami: korelacja 0,89 z liczbą słabych znaczników i 0,92 z sumą zapisu L2.MLP wzdłuż znacznika. Teraz liczymy sumę zapisu samej pary. Szkoda z dopisku daje z nią 0,86, a szkoda z **kontroli**, które znacznikami nie są, 0,90.

Większa suma znaczników to też dłuższa zmiana w kontroli. Taka korelacja nie rozróżnia więc, czy szkodzi kierunek znacznika, czy sama wielkość zmiany. Pokazuje tylko związek szkody z wielkością reakcji pary.

## Opis obok, bez werdyktów

| Co wpisane bez dopisku | Udział |
|---|---|
| cała reakcja L2.MLP na dopisek | 0,922 [0,890; 0,955] |
| jej część wzdłuż znacznika | 1,052 [1,015; 1,094] |
| cała reakcja bez pary | 0,020 [−0,008; 0,045] |
| para razy 0,5 | 0,123 [0,102; 0,145] |
| para razy 1,5 | 1,205 [1,141; 1,281] |
| para w przeciwną stronę | 0,346 [0,304; 0,397] |
| para rozłożona po równo na słowa | 0,070 [0,019; 0,116] |
| tylko neuron 90 | 0,278 [0,247; 0,311] |
| tylko neuron 430 | 0,037 [0,022; 0,052] |
| para bez części wzdłuż znacznika | 0,015 [0,009; 0,022] |

- **Szkoda rośnie szybciej niż zmiana:** połowa daje 12%, całość 57%, półtora raza 120%.
- **Przy dopisku odjęta sama część wzdłuż znacznika:** też znika cała szkoda, 1,061 [1,038; 1,091]. To prawie to samo co zatrzymanie pary, bo 99% kwadratu długości jej zmiany leży wzdłuż znacznika. Nie dowodzi to, że inny kierunek szkodziłby mniej.
- **Liczy się, jak zmiana jest rozłożona w tekście.** Ta sama suma rozłożona po równo prawie nie szkodzi. Nie wiadomo, czy decyduje skupienie na niektórych słowach, czy to, które to słowa.
- **Cała reakcja L2.MLP odtwarza bez dopisku około 92% szkody.** Jest dłuższa niż kontrole, więc nie wiadomo, ile szkodziłby inny kierunek tej długości.
- **Uwaga przesuwa się tak samo** po dopisku, po parze i po samym znaczniku: głowice warstw 3–9 patrzą na pierwsze miejsce o 0,20 mniej, a na oznaczone słowa o 0,13 więcej. Przy kontrolach średnia prawie się nie zmienia, ale bez prostego wniosku: [uwaga/WYNIK.md](uwaga/WYNIK.md).
- **Te same słowa:** zgodność ze szkodą z dopisku, słowo po słowie, to 0,74 dla samego znacznika, 0,58 dla pary i 0,41 dla kontroli. To tylko trop, bo kontrole szkodzą też dużo mocniej.

## Granice

- Losowe słowa i jeden mały model, z tokenem 0 na początku. To nie jest wynik o zwykłym tekście.
- Przedziały dotyczą tych 16 kierunków, a nie wszystkich możliwych.
- Wynik nie mówi, że znaczniki nie mają znaczenia. Dwie różne zmiany mogą szkodzić dwiema różnymi drogami.
- Znaczniki bez dopisku to stan, który w modelu normalnie nie występuje.

## Sprawdzenie

Log i tabela mają te same sumy SHA-256 co w chmurze. Udziały pary, znacznika, obu kontroli i średniej z innych tekstów policzyłem jeszcze raz własnym skryptem ([wynik/przelicz.py](wynik/przelicz.py)) z tabeli 64 tekstów: wartości są te same, końce przedziałów różnią się najwyżej o 0,03. Liczb z opisu obok nie przeliczyłem, pochodzą z programu. Surowe wartości są tylko w sesji w chmurze (`raw-zagadka5.json` `9f0d83c8…`).
