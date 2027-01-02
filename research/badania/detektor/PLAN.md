# Detektor porządku · Czy w wagach jest coś więcej niż szum?

Wersja 4, 2026-12-31, po pięciu niezależnych recenzjach i za zgodą na odczyt wag. Zapisana **przed** odczytem wag SmolLM2. Tylko `pomiar.py` otwiera pliki. Zamrożone skróty planu i kodu są w `SKROTY.sha256`.

## Pomysł

Ten sam model można zapisać na bardzo wiele sposobów. Neurony wolno przestawić, a część wnętrza głowicy obrócić i model nadal liczy to samo. Dlatego powtórka może być niewidoczna w surowych wagach.

Detektor robi trzy rzeczy:

1. **Usuwa dowolność zapisu.** Porównuje tylko to, co wpływa na działanie modelu.
2. **Szuka pięciu rodzajów porządku.**
3. **Pyta, czy to mógł być przypadek**, a potem, czy związek jest własny, czy wspólny dla wszystkich kawałków.

## Czego szuka

| Porządek | Pytanie |
|---|---|
| **Powtórzone głowice** | Czy dwie głowice robią to samo albo patrzą na to samo? |
| **Powtórzone neurony** | Czy ten sam neuron występuje w kilku miejscach? |
| **Proste głowice** | Czy głowica przepisuje to, co czyta, albo szuka tego samego, co sama ma? |
| **Połączenia** | Czy późniejszy kawałek czyta akurat to, co zapisał wcześniejszy? |
| **Wspólne kierunki w MLP** | Czy dużą macierz da się po części zastąpić kilkoma kierunkami? |

Połączenia odpowiadają pomysłowi z puzzlami: pokazują, które kawałki do siebie pasują.

## Dowolność, którą usuwamy

Test potwierdza na działającym małym modelu, że żadna z tych zmian nie zmienia wyniku (z dokładnością do błędów zaokrągleń):

- kolejność neuronów oraz przeniesienie skali i znaku między `up` i `down`,
- dowolna odwracalna zamiana wnętrza V, wyrównana we wszystkich O tej samej grupy,
- obrót i skala w każdej z 32 płaszczyzn Q i K,
- kolejność głowic w grupie i kolejność grup,
- mnożnik normy przeniesiony do wag albo z powrotem.

Potem wyrównujemy skalę współrzędnych, osobno dla macierzy czytających i piszących. Bez tego kilka bardzo dużych współrzędnych zasłaniało całą resztę. **Siła porządku jest więc liczona tak, jakby każda współrzędna była równie ważna.** Nie mówi wprost, jak ważny jest on dla modelu.

## Dlaczego można ufać alarmom

Założenie, które próbujemy obalić, brzmi: przy ustalonych wielkościach wag **każda współrzędna każdego kawałka ma własny, niezależny znak**. Każdy sprawdzian sprowadza się wtedy do sumy liczb o losowych znakach. Szansa, że taka suma przypadkiem przekroczy próg, ma dowiedzioną górną granicę (nierówność Hoeffdinga). Nie zależy ona od tego, jak duże są wagi.

- W całym przebiegu szansa choć jednego fałszywego alarmu to **najwyżej 1%**. Próg uwzględnia wszystkie ponad 4 miliardy sprawdzeń.
- Głowice z tej samej grupy dzielą K i V. Dlatego sprawdzamy u nich tylko to, co mają osobne: Q i O.
- „Fałszywy” znaczy tu: zgłoszony, choć znaki były niezależne. Alarm **nie mówi, skąd** wziął się związek ani czy jest ważny.

### Wspólne to nie to samo co własne

Pierwsza wersja planu obiecywała za dużo. Jeśli wszystkie kawałki wolą te same kierunki, założenie jest złamane, choć żadne dwa nie mają ze sobą nic szczególnego. W próbie recenzenta alarm podniosły wtedy wszystkie 1092 połączenia. Prawdziwe modele prawie na pewno takie są.

Dlatego liczymy dwa razy:

| Przebieg | Co znaczy alarm | Obietnica 1% |
|---|---|---|
| Zwykły | jest jakiś porządek, wspólny albo własny | dowiedziona |
| Po usunięciu kierunków wspólnych dla rodzaju macierzy | związek nie jest wspólny dla całego modelu, ale może być wspólny dla kilku warstw | przybliżona, sprawdzana kontrolą |

Usuwanie wspólnych kierunków lekko osłabia siłę prawdziwych powtórek, bo powtórka sama wchodzi do średniej. Tworzy też słabe pozorne „unikanie” w połączeniach. Dlatego w drugim przebiegu liczą się tylko połączenia powyżej 1.

## Pewne nie znaczy ważne

W pełnym rozmiarze detektor jest tak czuły, że w prawdziwym modelu zgłosi zapewne bardzo dużo słabych związków. Dlatego obok pewności podajemy siłę od −1 do 1:

| Siła | Nazwa |
|---|---|
| poniżej 0,3 | ślad, tylko do opisu |
| 0,3–0,7 | wyraźna, warto obejrzeć |
| co najmniej 0,7 | mocna, kandydat na wspólny zapis |

Ta sama liczba znaczy co innego dla różnych rodzajów porządku:

- **Pary głowic:** 0,7 to mniej więcej połowa wspólnej energii, a 0,3 to 9%.
- **Neurony:** siła to iloczyn podobieństw trzech wektorów. 0,7 wymaga średniego podobieństwa 0,89 (79% wspólnej energii), a 0,3 średniego 0,67 (45%).
- **Proste głowice:** 1 oznacza równe kopiowanie wszystkich 64 kierunków. Głowica, która tylko kopiuje, ale jedne kierunki mocniej, może mieć nawet 0,3. Dlatego podajemy też drugą miarę: jaka część działania ma jeden znak. Dla czystego kopiowania wynosi ona 1, a dla szumu około 0.

Ujemna siła oznacza odwrotność, na przykład głowicę, która usuwa to, co inna zapisuje, albo dwa neurony, które otwierają się razem i się znoszą. Siła 0 przy pewnym alarmie znaczy, że o wyniku decyduje kilka ogromnych współrzędnych. Dla połączeń podajemy, ile razy więcej sygnału przechodzi, niż wynikałoby z przypadku. Dla wspólnych kierunków podajemy udział energii. Ich liczba jest orientacyjna.

## Wyniki na sztucznych wagach

**Szum:** 240 małych modeli bez związków, po 40 z każdego z sześciu rodzajów: zwykły, ciężkie ogony, ogromne współrzędne, identyczne wielkości wag we wszystkich warstwach, głowice o trzech kierunkach, neurony z trzema jednakowymi wektorami. **Fałszywych alarmów: 0.**

**Ukryty porządek:** każdy wzór znaleziony we właściwym miejscu, zawsze po przestawieniu całego modelu. Zwykłe porównanie wag przestaje go wtedy widzieć.

**Pełny rozmiar** (30 warstw, 106 milionów wag, jeden sztuczny model z pięcioma wzorami każdego rodzaju):

- głowice i połączenia: znalezione wszystkie, nawet przy 90% szumu,
- neurony: 20 z 20 do 80% szumu i 18 z 20 przy 90%,
- jeden wspólny kierunek: znaleziony od 0,3% energii macierzy, niewidoczny przy 0,1%,
- po usunięciu wspólnych kierunków wynik jest prawie ten sam, tylko neuronów przy 90% szumu jest 17 z 20,
- czas około minuty na procesorze na jeden przebieg.

**Wspólne kierunki bez własnych związków:** 36 małych modeli trzech rodzajów i 36 modeli z szumem. Zwykły przebieg daje w pierwszych bardzo dużo alarmów, a po usunięciu wspólnych kierunków **nie ma żadnego**. Ukryte głowice, neurony i połączenia zostają widoczne.

**Celowe psucie kodu:** testy wykryły 144 ze 146 zepsutych odmian wersji 3 i 28 z 29 odmian części dodanych w wersji 4. Pozostałe trzy praktycznie nie wpływały na wyniki.

**Niespodzianka:** detektor zgłosił też 10 par, których celowo nie ukrywaliśmy. Były to wszystkie pary głowic kopiujących. Robią po części to samo, więc alarm był słuszny. Takie pary o sile poniżej 0,3 liczymy osobno jako wtórne, bo k głowic kopiujących daje k(k−1)/2 par. Silniejszych par samo kopiowanie nie tłumaczy, więc zostają w wyniku.

## Czego detektor nie zobaczy

- Porządku, który widać dopiero w działaniu na tekstach.
- Jednej funkcji rozłożonej cienko na bardzo wiele kawałków.
- Wzorów spoza tabeli, na przykład głowicy „patrz na poprzedni token”.
- Słabych powtórek neuronów, o średnim podobieństwie wektorów poniżej 0,3. To sito dla szybkości.
- Głowic patrzących na to samo, jeśli różnią się obrotem w bardzo wolnych płaszczyznach pozycji. Na krótkich tekstach model prawie nie widzi tej różnicy, a my jej nie usuwamy.
- Różnicy między porządkiem własnym a wspólnym tylko dla kilku sąsiednich warstw. Usuwamy to, co wspólne dla całego modelu.
- Wspólnych kierunków wewnątrz pojedynczej głowicy.
- Podobieństwa do innego modelu, bo tam współrzędne znaczą co innego.

## Pomiar na SmolLM2-135M-Instruct

Czytamy tylko wagi z pliku ONNX, który jest już na dysku. Bez tekstów, pobierania, karty graficznej i uruchamiania modelu. 14 przebiegów, około 15 minut. Te zasady zamrażamy przed odczytem:

1. **Kontrola kodu:** te same wagi z wymieszanymi znakami, 5 razy, przebieg zwykły. Musi wyjść 0 alarmów, inaczej program nie policzy prawdziwych wag. Sprawdza to tylko program, a nie sens alarmów.
2. **Kontrola wspólnych kierunków:** wagi, w których zostają kierunki wspólne dla całego modelu, a znikają związki między konkretnymi kawałkami, 5 razy, przebieg drugi. Rodzajów, w których wyjdzie choć jeden alarm, w drugim przebiegu nie opisujemy jako związków. Cisza nie wyklucza kierunków wspólnych dla kilku sąsiednich warstw, więc nigdy nie piszemy, że związek jest „tylko między tymi dwoma”.
3. **Kontrola dodatnia:** w kopii prawdziwych wag, w skali, w której pracuje detektor, ukrywamy po jednym wzorze każdego rodzaju, przy 50% szumu, w warstwach i głowicach zapisanych w `pomiar.py`. Neuron to pierwszy, który w obu warstwach nie jest prawie martwy. Wspólny kierunek dostaje 3% energii jednej macierzy. Wzór jest znaleziony, jeśli w tym miejscu nie było wcześniej alarmu, a teraz jest, albo siła wzrosła o co najmniej 0,1 (połączenia 0,5, wspólny kierunek 1,5% energii). Mniejszy wzrost to „nierozstrzygnięte”. Wszystkie wzory muszą się znaleźć w zwykłym przebiegu, a głowice, neurony i połączenia także w drugim. Jeśli któryś się nie znajdzie, brak alarmów tego rodzaju nic nie znaczy.
4. **Cztery pytania:**
   - ile jest mocnych par powtórzonych głowic,
   - ile mocnych par powtórzonych neuronów,
   - ile mocnych głowic kopiujących lub dopasowujących, a obok ile takich, których działanie ma w co najmniej 70% jeden znak,
   - jaką część energii MLP niosą wspólne kierunki: średnia z 30 macierzy każdego rodzaju, zero tam, gdzie nic nie ma, tylko przebieg zwykły. Szukamy najwyżej 32 kierunków w macierzy, więc to dolna granica. Podajemy też, ile macierzy doszło do tego limitu.

   Trzy pierwsze liczymy w obu przebiegach. Mocna siła to co najmniej 0,7, dodatnia lub ujemna. Obok podajemy liczbę od 0,3 (razem z mocnymi), liczbę ujemnych oraz ile różnych części i oddzielnych grup tworzą te pary, bo jedna część powtórzona k razy daje k(k−1)/2 par.
5. **Mapa połączeń:** 20 najsilniejszych z drugiego przebiegu, jako opis. Połączenia od 1,5 opisujemy razem z odległością warstw, a słabsze podajemy tylko jako liczbę.
6. **Wspólne kierunki dla rodzaju macierzy:** ile energii ma najsilniejszy i 10 najsilniejszych, jako opis.

Kontrole 2 i 3 oraz prawdziwe wagi ruszają dopiero po czystej kontroli kodu. Liczy się tylko pierwszy katalog z wynikami. Każdy krok zapisuje skrót planu, kodu i wag, z których powstał.

Gotowego kroku nie liczymy drugi raz. Jeśli po odczycie wag trzeba będzie coś zmienić, napiszemy to w raporcie, a wynik ze zmienioną zasadą będzie tylko opisem.

**„Mocnego porządku nie ma” też jest wynikiem.** Znaczyłoby to, że w tych pięciu rodzajach nie ma łatwych powtórek do zapisania krócej.

**Późniejszy pomysł:** licznik tajemniczości. Znaleziony wzór zapisujemy jako krótką funkcję w AIM, podmieniamy kawałek modelu i mierzymy stratę na nowych tekstach. To wymaga osobnego planu.
