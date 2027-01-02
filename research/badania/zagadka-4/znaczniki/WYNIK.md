# Czy szkoda rośnie ze słabymi znacznikami? Tak, wyraźnie

**Im więcej słabych znaczników dopisek wywołuje w tekście, tym większa szkoda w kopiowaniu: korelacja rang 0,89 [0,81; 0,94].** To samo widać w 37 tekstach, w których nie zmienił się żaden mocny znacznik: 0,89 [0,77; 0,95]. To związek, nie dowód przyczyny.

Liczone 2.01.2027 z zapisanych liczb czwartej próby, bez modelu. Pytania i program zamroziłem przed policzeniem ([PYTANIA.md](PYTANIA.md), [ZAMROZENIE.txt](ZAMROZENIE.txt)). Pełny wynik: [wynik.txt](wynik.txt). Dane do przeliczenia: [tabela-znaczniki.txt](tabela-znaczniki.txt), [tabela-szkoda.txt](tabela-szkoda.txt); ich sumy zgadzają się z plikami w chmurze.

## Główne pytania

| Pytanie | Wynik | Korelacja |
|---|---|---|
| Czy szkoda rośnie z liczbą słabych znaczników, 64 teksty | **rośnie** | 0,891 [0,807; 0,936] |
| To samo w 37 tekstach bez zmiany mocnych znaczników | **rośnie** | 0,893 [0,768; 0,946] |

| Teksty | Nowe słabe znaczniki | Średnia szkoda |
|---|---:|---:|
| jedna trzecia z najmniejszą liczbą | 2–10 | 1,20 |
| środkowa | 10–15 | 2,97 |
| jedna trzecia z największą liczbą | 16–29 | 5,92 |

## Liczba znaczników czy łączny zapis?

Suma zmian zapisu L2.MLP w tekście wiąże się ze szkodą jeszcze trochę mocniej: 0,919 [0,851; 0,951], a w 37 tekstach 0,916 [0,812; 0,956]. Obie miary są prawie tym samym (0,93). Nie wiadomo więc, czy liczy się liczba słabych znaczników, czy po prostu łączny zapis przy wielu słowach.

## Opis obok

- **Mocne znaczniki i jakość kopiowania bez dopisku tego nie tłumaczą.** Po ich odjęciu zostaje 0,881 [0,799; 0,924].
- **Nie widać, żeby wystarczała sama wielkość zmiany.** Szkoda z losowej zmiany tej samej długości nie ma widocznego związku z liczbą znaczników: −0,007 [−0,259; 0,244]. To słaba kontrola: losową zmianę dodano do biegu z pełnym dopiskiem, więc mierzy dodatkową szkodę w tekstach już uszkodzonych. Słabego związku nie wyklucza.
- **Liczba mocnych znaczników słabiej przewiduje szkodę**: 0,366 dla L2 i 0,441 dla L11. Częściowo dlatego, że są rzadkie: 47 z 64 tekstów nie ma żadnego. Mogą jednak szkodzić dodatkowo.

## Wewnątrz tekstu

Trudniej skopiować to słowo, przy którego miejscach zapis urósł. Liczą się miejsce bieżące, słowo do skopiowania i słowo przed nim w pierwszej kopii. Każdy przedział leży powyżej zera. Trzy miejsca razem tłumaczą 30% zmienności, która zostaje po odjęciu średniej tekstu i średniej miejsca. Słowo bieżące i słowo przed nim to to samo słowo w dwóch kopiach, a ich zapisy są bardzo podobne (0,83). Nie da się więc uczciwie powiedzieć, które z nich liczy się bardziej.

Rachunek dodany po wyniku, z tabel:
- **Przy oznaczonych słowach szkoda jest większa.** Słowa z zapisem co najmniej 0,10 w którymś z tych trzech miejsc to 37% słów i 73% szkody, średnio 6,56. Słowa z zapisem poniżej 0,05 we wszystkich trzech: średnio 0,90. Część tej różnicy bierze się z tekstu i miejsca, po ich odjęciu maleje z 5,66 do 3,40.
- **Słowa bez znaczników też tracą więcej w tekstach, w których jest ich dużo**: 2,33 wobec 0,51 (górna i dolna jedna trzecia z 63 tekstów, według liczby słabych znaczników z dopiskiem). Coś działa więc na cały tekst, a nie tylko na własne słowo.

Znaczników i szkody przybywa ku końcowi tekstu. Nie tłumaczy to korelacji między tekstami, bo każdy ma te same miejsca.

## Co z tego wynika razem z czwartą próbą

1. Gdy na dopisek nie reagują tylko neurony 90 i 430, a reszta sieci działa swobodnie, szkoda średnio znika. To pokazała ingerencja. Przy zatrzymanych MLP warstw 2–15 ta para też nie reaguje, a zostaje około 61% szkody.
2. W zwykłym biegu szkoda rośnie z tym, jak dużo L2.MLP zapisuje wzdłuż znacznika, między tekstami i między słowami.

Razem przemawia to za hipotezą z planu w zmienionej postaci: **mocny znacznik nie jest do szkody potrzebny, a szkoda rośnie z łącznym zapisem przy wielu słowach.**

## Czego to nie dowodzi

- W tekstach z większą liczbą znaczników sam dopisek może być mocniejszy i szkodzić inną drogą. Jego wielkości w poszczególnych tekstach nie sprawdziłem.
- Te same słowa mogą dostawać znacznik i z innego powodu źle znosić dopisek.
- Nie wiadomo, czy znaczniki same wystarczą do szkody. Rozstrzygnęłoby to wpisanie ich bez dopisku, także przy innych słowach. Takiego biegu nie było.
- Nie zmierzono, czy znaczniki odciągają uwagę głowic.
- Najmniejsza suma zmian to 1,92 i szkoda jest tam bliska zera. Dalej rośnie mniej więcej po prostej. Co dzieje się poniżej, z tych danych nie wynika.
- Losowe słowa w jednym małym modelu. Analiza powstała po wyniku próby, na tych samych tekstach.

Osobno napisane przeliczenie z tabel ([przeliczenie.py](przeliczenie.py)) daje 0,90 i 0,92 dla zbliżonych miar: liczy znaczniki z dopiskiem, bez odejmowania stanu bez dopisku, a w drugiej liczbie bierze 47 tekstów bez mocnego znacznika L2. Dwie niezależne kontrole nie znalazły złych liczb. Osłabiły jednak kilka wniosków pierwszej wersji, między innymi „wiele słabych, a nie jeden mocny”. Wynik trzyma się też bez 15 tekstów o największej szkodzie (0,78).
