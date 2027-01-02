# Trzecia próba zagadki: jak dopisek szkodzi kopiowaniu

**Dopisek głowic L2.H3 i L2.H8 szkodzi dopiero, gdy jest duży. Połowa dopisku daje 7,5% zwykłej szkody. Kontrole przeszły, ale cztery z siedmiu pytań zostały nierozstrzygnięte.**

Jeden bieg SmolLM2-135M-Instruct w chmurze, 2027-01-01, 64 nowe teksty z losowych słów, 131 warunków, 871 s. Plan, program i progi zamroziłem przed biegiem ([PLAN.md](PLAN.md), [ZAMROZENIE.txt](ZAMROZENIE.txt)). Bez powtórki. Pełny zapis: [wynik/zapis-biegu.txt](wynik/zapis-biegu.txt).

„Dopisek” to to, co głowica dokłada do kolejnych słów. „Wczesna część” to głowica lub MLP z warstw 0–1 wyłączone tylko na pierwszym miejscu tekstu. Liczby to zmiana przewagi właściwego słowa, w nawiasie przedział 95%.

## Werdykty z planu

| Pytanie | Werdykt | Liczby |
|---|---|---|
| Czy zjawisko wróciło | **tak** | obie głowice i 11 z 11 wczesnych części |
| A2. Nagły skok u pojedynczych słów? | nierozstrzygnięte | największy krok 41% szkody [39,5; 42,7]; „skok” wymagał dolnej granicy 50%, „bez skoku” górnej do 35% |
| A3. Jak łączą się oba dopiski? | nierozstrzygnięte | najbliżej „potrzebne oba”, błąd 8,4% rozpiętości; próg 5% |
| B1. Czy L2.H0 przenosi skutek wczesnych części? | **niesie** | 18,7% [16,9; 21,2], patrz zastrzeżenie |
| Czy wystarczą L2.H0, H3 i H8? | **nie wystarczają** | 60% [56; 65], próg 70% |
| B2. Rola L2.H0 | nierozstrzygnięte | wyłączenie: +0,26 [0,08; 0,43] |
| C1. Czy dopisek L2.H8 zależy od tokenu 0? | **po części** | zostaje 60% [53; 67] |
| C2. Którą drogą? | nierozstrzygnięte | przez początek 17%, przez słowa 49% |

## Krzywa szkody

| Wielkość dopisku | 0 | 0,25 | 0,5 | 0,75 | 1 | 1,25 | 1,5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Przewaga względem zwykłego biegu | +2,93 | +2,90 | +2,71 | +1,88 | 0 | −2,78 | −5,73 |

Kształt jest taki sam jak w drugiej próbie, na innych tekstach.

## Zastrzeżenie do B1

Werdykt „niesie” trzyma się na jednej części. Udział L2.H0 dla L1.MLP wynosi 2,94, dla L1.H2 0,67, a dla L1.H7 0,10. Dla pozostałych ośmiu jest ujemny. Bez L1.MLP wspólny udział L2.H0 wychodzi około −6%. Tego rachunku nie było w planie, policzyłem go po wyniku z zaokrąglonych liczb. Werdykt zostaje zgodny z planem, ale nie opisuje ogólnej roli tej głowicy.

## Trop znaleziony po wyniku, niesprawdzony

Przy połowie dopisku zmiana w L11.MLP na miejscach słów wynosi tylko 2,7% pełnej zmiany (0,5 oznaczałoby zwykłą proporcję), a jej długość jest jedną z największych w sieci. Największą ma L28.MLP (5,0%). Tam próg jest najwyraźniejszy. Antigravity opisało osobno, że L11.MLP zapisuje na pierwszym miejscu tekstu ogromną wartość, a L28 i L29 ją kasują.

Hipoteza: duży dopisek upodabnia niektóre słowa do pierwszego miejsca w tekście, a wtedy L11.MLP traktuje je podobnie.

**Poprawka z 2027-01-02, trop jest słabszy, niż najpierw napisałem.** Podana długość to pierwiastek z sumy po 31 ocenianych słowach tekstu (potem średnia po tekstach), a nie średnia na słowo. Na słowo wypada około 788, a Antigravity podaje 24 428 dla pierwszego miejsca. Gdyby pojedyncze słowo dostawało pełną taką wartość, w całej próbie wystarczyłyby około 2 słowa z 1984. Dla L2.MLP byłoby to około 40 słów, dla L28.MLP około 14. To przeliczenie zakłada pełną wielkość zmiany i porównuje różne teksty. Tego wyniku nie można jednak użyć do odrzucenia tropu, jak napisałem w pierwszej poprawce: próba mierzyła warstwy tylko przy słowach powtórki, a nie przy pierwszych 32 słowach, z których głowice kopiują. Jeden znacznik tam mógłby zaszkodzić całemu tekstowi. Rozkład po tekstach jest w surowym pliku, rozkładu po słowach nie zapisałem.

## Granice

- Losowe słowa i jeden model, nie zwykły tekst.
- Nie wiadomo, czemu duży dopisek szkodzi; zmierzony jest kształt, nie przyczyna.
- Surowe wartości (`raw-zagadka3.json`, SHA-256 `884f62ae…`, `zagadka3.json`, `7b742fe4…`) są tylko w sesji `session_015JReFUSBDa3WY9rY5J9CNn`.
