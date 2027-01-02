# Zagadka 2: czy to dopisek z początku tekstu psuje kopiowanie. Plan 2, 1.01.2027

Zgoda właściciela obejmuje plan, program i testy na sztucznych sieciach. **Bieg na SmolLM2 wymaga osobnej zgody.**

Plan 2 powstał po dwóch niezależnych kontrolach planu 1, przed jakimkolwiek biegiem na modelu. Zmiany są na końcu.

## Skąd pytanie
W pierwszej próbie (`../claude-zagadka/WYNIK.md`) wyłączenie 12 wczesnych części poprawiało powtarzanie losowych słów, ale tylko w tekstach zaczynających się tokenem 0. Po wyniku powstała hipoteza:

1. Części warstw 0 i 1 zostawiają w pierwszym miejscu ślad tokenu 0.
2. Głowice L2.H3 i L2.H8 czytają ten ślad i dopisują coś od siebie do dalszych słów.
3. Ten dopisek przeszkadza w kopiowaniu.

Hipoteza powstała po wyniku, więc sprawdzamy ją na nowych tekstach. Zasady są ustalone przed biegiem.

## Teksty i miara
64 nowe ciągi, ziarno 31005: początek, 32 różne losowe słowa, te same słowa jeszcze raz. Miara jak poprzednio: log odds właściwego słowa przy słowach 2–32 powtórki, plus oznacza lepsze kopiowanie. Przedziały 95% z losowania całych ciągów, te same losowania dla porównywanych wersji.

**Badane części** to wszystkie z warstw 0 i 1, których zero w samym pierwszym miejscu dało poprzednio co najmniej 1,0: L0.H1, H2, H3, H8 oraz L1.H2, H4, H5, H6, H7, H8 i MLP. Razem 11. Trzech z nich (L1.H4, H5, H8) nie było na liście dwunastu. „Poprawa” niżej to poprawa po zerze tylko w pierwszym miejscu. Część powtórzyła się, gdy poprawa wynosi co najmniej 1,0 i jej przedział leży powyżej zera.

## Pięć sprawdzianów

**1. Którędy idzie poprawa.** Na wejściu warstwy 3 stan dzieli się na dwie części: pierwsze miejsce i dalsze słowa. Każdy skutek musi przejść przez jedną z nich. Podstawiamy osobno zmienione dalsze słowa i osobno zmienione pierwsze miejsce, resztę zostawiając jak w zwykłym przebiegu.
- część działa **przez dalsze słowa**: ich udział co najmniej 0,7, a udział pierwszego miejsca najwyżej 0,3
- **przez pierwsze miejsce**: odwrotnie
- inaczej **po części**, a gdy przedział któregoś udziału jest szerszy niż ±0,2, **niepewne**
- **TAK**, gdy powtórzyło się co najmniej 8 z 11 części i co najmniej 80% z nich działa przez dalsze słowa. **NIE**, gdy tyle samo działa przez pierwsze miejsce. Inaczej, także gdy powtórzyło się mniej niż 8, **mieszane**.

**2. Czy przez L2.H3 i L2.H8.** Zerujemy część w pierwszym miejscu, ale zapis tych dwóch głowic przy dalszych słowach utrzymujemy jak w zwykłym przebiegu. Liczymy, jaka część łącznej poprawy wszystkich powtórzonych części znika. Tak samo dla pozostałych siedmiu głowic warstwy 2 razem, dla wszystkich dziewięciu i dla każdej osobno.
- Próba odwrotna: zwykły przebieg, do którego przenosimy **tylko** zapis tych dwóch głowic z przebiegu z wyzerowaną częścią. Liczymy, jaka część poprawy zostaje.
- **TAK**: znika co najmniej połowa, liczona od dołu przedziału, i znika więcej niż przy siedmiu pozostałych, z przedziałem różnicy powyżej zera
- **NIE**: góra obu przedziałów najwyżej 0,25, czyli droga przez te głowice nie jest ani konieczna, ani wystarczająca
- **wystarczają, ale nie są konieczne**: znika najwyżej 0,25 (góra), a w próbie odwrotnej zostaje co najmniej 0,5 (dół). To nie odrzuca hipotezy.
- inaczej **częściowo**

**3. Czy te głowice czytają początek.** Zapis głowicy przy dalszym słowie to suma wkładów z wcześniejszych miejsc. Odejmujemy tylko wkład z pierwszego miejsca, reszty wag nie ruszamy. Porównujemy z poprawą po wyłączeniu całego zapisu głowicy przy dalszych słowach.
- **TAK** dla głowicy: odjęcie początku daje co najmniej 0,7 tej poprawy, a odjęcie całej reszty najwyżej 0,3, przy przedziałach nie szerszych niż ±0,2
- **NIE**: odjęcie początku daje najwyżej 0,3, przy tej samej szerokości obu przedziałów. Inaczej **częściowo albo niepewne**

**4. Czy szkodzi treść pochodząca z tokenu 0.** Te same słowa poprzedzamy tokenem 0 albo zwykłym słowem i przenosimy zapis obu głowic przy dalszych słowach między przebiegami.
- zapis z tekstu ze zwykłym słowem wstawiony do tekstu z tokenem 0: **ulga**, jeśli daje co najmniej 0,7 poprawy po wyłączeniu obu głowic, z dołem przedziału ponad 0,5
- zapis z tekstu z tokenem 0 wstawiony do tekstu ze zwykłym słowem: **szkoda**, jeśli kopiowanie spada o co najmniej 1,0, a góra przedziału leży poniżej −0,5
- kontrola: zapis z tokenem 0, ale z innych ciągów słów, średnio z ośmiu dawców. Zmiana ma wynieść najwyżej 0,2 poprawy po wyłączeniu obu głowic, w obie strony, razem z przedziałem. Gdy kontrola nie przejdzie, sprawdzian 4 nie ma werdyktu, a łączny wynik to najwyżej „częściowo”.
- **TAK** przy uldze i szkodzie. **NIE**, gdy brak obu jest wykazany: góra przedziału ulgi najwyżej 0,3 i dół przedziału szkody powyżej −0,5. Przy jednym z dwóch **w jedną stronę**, inaczej **niepewne**.

**5. Czy ślad zostawiają te wczesne części.** W tekście z tokenem 0 wszystkie 11 części dostaje w pierwszym miejscu swój zapis z tekstu ze zwykłym słowem. Sam token 0 zostaje. Porównujemy z ulgą ze sprawdzianu 4.
- **TAK**: co najmniej 0,7 tej ulgi, z dołem przedziału ponad 0,5
- **NIE**: góra przedziału najwyżej 0,3. Wtedy części są potrzebne, ale treść z tokenu 0 idzie inną drogą.
- inaczej **częściowo**. Gdy sama zamiana dopisku nie daje ulgi co najmniej 1,0, nie ma werdyktu.
- Zamianę w drugą stronę podajemy jako opis.

## Łączny werdykt
- **Hipoteza potwierdzona**: pięć razy TAK, w sprawdzianie 3 dla obu głowic.
- **Hipoteza odrzucona**: NIE w sprawdzianie 1, 2, 4 albo 5, albo NIE dla obu głowic w sprawdzianie 3. Odrzucona jest wtedy w zapisanej postaci. Podajemy, który z trzech punktów upadł, a które się utrzymały.
- Inaczej **częściowo**, z listą sprawdzianów, które nie przeszły.

Gdy powtórzy się mniej niż 8 części albo wyłączenie przy dalszych słowach którejś głowicy lub obu razem nie poprawi kopiowania o co najmniej 1,0 z przedziałem powyżej zera, piszemy **nie powtórzyło się** i nie ogłaszamy werdyktu.

## Opis bez werdyktu
- **Dawka.** Zapis obu głowic przy dalszych słowach mnożymy przez 0; 0,25; 0,5; 0,75; 1,5 i 2. Z tej krzywej przewidujemy skutek 11 części i 32 losowych zmian początku wyłącznie z tego, ile dopisku po nich zostaje. Dla obu rodzajów liczymy skutek idący przez dalsze słowa. Błąd podajemy osobno dla części i dla losowych zmian, razem z liczbą punktów poza krzywą. Jeśli przewidywanie jest bliskie, wyjaśnia też, czemu losowe zmiany tej samej wielkości nie pomagały. Losowe zmiany robimy jak poprzednio, dla L0.H3, L0.H8, L1.H2 i L1.H7.
- **Stały dopisek.** Zapis obu głowic zastępujemy jednym wektorem, średnią z osobnych 32 ciągów (ziarno 31006), takim samym przy każdym słowie.
- **Czy dopisek jest wszędzie taki sam.** Podajemy jego wielkość osobno w czterech częściach tekstu.
- Zasłonięcie początku tym głowicom z ponownym rozdzieleniem wag.
- Odjęcie wkładu początku każdej z pozostałych siedmiu głowic.
- Jak zmienia się uwaga głowic kopiujących.

## Program i kontrole
`skrypty/zagadka2.py` korzysta z niezmienionego `zagadka.py` z pierwszej próby. Sam sprawdza rachunek i pisze CHECKS OK albo FAILED, przy FAILED nie ogłaszamy wyniku:
- własny przebieg równy przebiegowi debuggera
- podstawienie obu części stanu naraz daje cały skutek
- wkład początku i reszty sumują się do całego zapisu (tu próg 10⁻³ z powodu zaokrągleń, w pozostałych 10⁻⁴)
- pierwsze miejsce ma w tym modelu bardzo duże liczby, więc błąd liczymy też osobno dla samych słów
- przeniesienie własnego zapisu niczego nie zmienia
- brak liczb nieskończonych

Testy mają sztuczną sieć zbudowaną zgodnie z hipotezą i sześć sieci, w których coś jest fałszywe: początek działa sam, dopisek niosą inne głowice, głowice biorą go ze słów zamiast z początku, każde słowo otwierające działa tak samo jak token 0, wczesne części tylko wskazują miejsce, a treść bierze się z samego tokenu 0, wystarczy usunąć jedną z dwóch rzeczy. Każda musi dostać właściwy werdykt. Jest też sieć losowa, na której każdy warunek porównujemy z osobno napisanym zwykłym rachunkiem.

Program zapisuje wyniki po każdej części. Gdy bieg się przerwie, `zagadka2.py judge raw-zagadka2.json` ocenia tylko pełne bloki tekstów i podaje ich liczbę. Taki wynik opisujemy jako niepełny.

## Koszt
Ostatnio prognoza była pięć razy za niska, bo mierzyła niepełny przebieg. Teraz program mierzy pełny warunek i mnoży przez liczbę warunków. Szacunek z poprzedniego biegu: około 290 warunków w każdym z dwóch bloków, 30–40 minut. Program nie zaczyna, gdy prognoza przekracza 60 minut. Limit 75 minut i 6 GB. Jeden bieg, bez powtórki po zobaczeniu wyniku.

## Ograniczenia
- Losowe słowa w jednym małym modelu. Wynik nie mówi, czy dopisek szkodzi zwykłemu tekstowi.
- Podstawianie stanów tworzy układy, które w zwykłym przebiegu nie występują.
- Części i głowice wybrano po wyniku pierwszej próby. Nowe są tylko teksty.
- Nawet potwierdzona hipoteza nie powie, czemu dopisek przeszkadza głowicom kopiującym.

## Co zmieniły kontrole
- Sprawdzian 4 mówił NIE także wtedy, gdy wynik był tylko nieprecyzyjny, i sam odrzucał hipotezę. Teraz NIE wymaga wykazania, że skutku nie ma.
- Kontrola w sprawdzianie 4 była tak ciasna, że według szacunku z pierwszej próby zwykle przepadałaby przez sam szum. Teraz bierze średnią z ośmiu dawców i próg względny.
- Doszedł sprawdzian 5. Bez niego program potwierdzał hipotezę w sieci, w której wczesne części nie niosą niczego z tokenu 0.
- W sprawdzianie 2 doszła próba odwrotna. Bez niej program odrzucał hipotezę w sieci, w której cała poprawa szła tą drogą.
- Zdanie „dopisują to samo do wszystkich słów” wypadło z hipotezy, bo żaden sprawdzian go nie sprawdzał. Został opis.
