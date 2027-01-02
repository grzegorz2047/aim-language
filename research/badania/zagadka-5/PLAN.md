# Zagadka 5: czy same znaczniki psują kopiowanie. Plan 3, 2.01.2027

**Pytanie:** czy kopiowanie psuje się, gdy do biegu bez dopisku wpiszemy samą reakcję neuronów 90 i 430, także przy innych słowach. **Program jest gotowy. Bieg wymaga osobnej zgody.** Plan 3 powstał po dwóch rundach niezależnych kontroli, po trzy w każdej, przed jakimkolwiek biegiem na modelu. Zmiany są na końcu.

## Skąd pytanie
- Dopisek głowic L2.H3 i L2.H8 szkodzi kopiowaniu. Gdy nie reagują na niego tylko neurony 90 i 430 w L2.MLP, szkoda znika (czwarta próba, udział 1,036).
- Szkoda rośnie z tym, jak dużo L2.MLP zapisuje wzdłuż znacznika (korelacja 0,89–0,92).

Pierwsze mówi, że reakcja pary jest **potrzebna**. Drugie jest tylko związkiem. Nie wiadomo, czy ta reakcja **wystarcza** bez dopisku. Możliwe też, że te same teksty i słowa dostają znaczniki, a źle znoszą dopisek z innego powodu.

## Próba
64 nowe ciągi, ziarno 31011: token 0, 32 losowe słowa i te same słowa jeszcze raz. Miara jak poprzednio: log odds właściwego słowa przy słowach 2–32 powtórki. Przedziały 95% z losowania całych ciągów.

**Szkoda** to różnica między biegiem bez dopisku i z dopiskiem. Warunek wstępny: co najmniej 1,0, poza zerem. Inaczej nie ma werdyktów.

**Bieg podstawowy to bieg bez dopisku.** Do zapisu L2.MLP przy słowach dodajemy zmianę, a reszta sieci działa swobodnie. Pierwszego miejsca nie ruszamy. **Udział** to szkoda z tej zmiany podzielona przez szkodę z dopisku.

**Znacznik** to kierunek zapisu L2.MLP w pierwszym miejscu.

### Trzy werdykty
1. **Para:** pełna zmiana, jaką dopisek wywołuje w zapisie neuronów 90 i 430.
2. **Sam znacznik:** tylko ta część zmiany pary, która leży wzdłuż znacznika.
3. **Przy innych słowach:** zmiana pary wzięta z innego tekstu, w tych samych miejscach. Każdy tekst dostaje ją kolejno od czterech innych, liczy się średnia. Przedział losuje teksty, które dają, i te, które dostają. Jest ostrożny, zwykle szerszy niż 95%.

Dla każdego:
- **wystarcza**: cały przedział od 0,5
- **nie wystarcza**: cały przedział do 0,15
- **po części**: cały przedział między 0,15 a 0,5
- inaczej **nierozstrzygnięte**

„Wystarcza” znaczy „daje co najmniej połowę szkody tej wielkości”, a nie „daje całą”.

### Czy to właśnie ten kierunek?
Dowolna zmiana tej długości też może szkodzić. Dlatego robimy 16 kontroli. Każda ma przy każdym słowie długość i znak zmiany pary oraz jeden stały kierunek dla wszystkich słów i tekstów:
- 8 razy kierunek zapisu dwóch innych neuronów L2.MLP
- 8 razy kierunek losowy

Kierunki podobne do znacznika lub do zmiany pary (cosinus co najmniej 0,2) pomijamy przed biegiem. Cosinus każdego użytego kierunku jest w wyniku.

Dopisek do werdyktu dostają para i sam znacznik, jeśli „wystarcza” lub „po części”:
- **swoiste**: dla obu rodzajów różnica od ich średniej ma cały przedział od 0,15, średnia kontroli ma cały przedział poniżej 0,5, i żadna z 16 kontroli nie szkodzi tyle samo
- **nieswoiste**: dla obu rodzajów cały przedział różnicy leży do 0,15, a same kontrole szkodzą, czyli ich średnia ma cały przedział od 0,15
- inaczej **swoistość nierozstrzygnięta**

Kontrole mają długość całej zmiany pary, więc dla samego znacznika są za długie. Dlatego sam znacznik może dostać tylko „swoiste” albo „swoistość nierozstrzygnięta”.

Przedziały dotyczą tych 16 kierunków, a nie wszystkich możliwych. Gdy szkoda jest bliska najwyższej możliwej, jedna kontrola może dorównać parze przypadkiem. Wtedy swoistość zostaje nierozstrzygnięta.

## Jak czytamy wynik
Program sam wypisuje zdania według tych reguł. Każde pytanie dostaje swoje zdanie, także gdy odpowiedź brzmi „nierozstrzygnięte”.

Wielkość szkody podajemy zawsze tak samo: **co najmniej połowa szkody**, **od 15% do 50%**, **najwyżej 15%** albo **nierozstrzygnięte**. „Najwyżej 15%” nie znaczy „nie szkodzi”.

1. **Reakcja pary bez dopisku:** wielkość.
2. **Kierunek pary**, gdy o niego pytamy: liczy się, nie wiadomo, albo inne kierunki szkodzą co najmniej podobnie. Zawsze z liczbą, ile dają średnio inne kierunki.
3. **Para zatrzymana przy dopisku:** zabiera co najmniej połowę szkody (cały przedział od 0,5), mniej niż połowę (cały poniżej 0,5) albo nie wiadomo.
4. **Sam znacznik z zapisu pary:** wielkość i czy liczy się jego kierunek.
5. **Zapis pary bez znacznika:** wielkość.
6. **Zmiana pary z innego tekstu, w tych samych miejscach:** wielkość. Jeśli różnica między własnym a cudzym tekstem ma cały przedział od 0,15, dochodzi zdanie, że własna szkodzi bardziej. Nie wiadomo wtedy, czy chodzi o słowa, czy o cały tekst.
7. Gdy para nie daje na pewno połowy szkody: wielkość dla pary razy 1,5, dla całej reakcji L2.MLP i dla tej reakcji bez pary. Cała reakcja jest dłuższa i nie ma własnych kontroli.

Na końcu jest jeden wniosek:

| Warunek | Wniosek |
|---|---|
| para wystarcza, swoiste, para zatrzymana od 0,5 | reakcja pary jest potrzebna i sama daje co najmniej połowę szkody |
| do tego sam znacznik wystarcza, swoiste, a zapis pary bez znacznika daje najwyżej 15% | a robi to znacznik |
| para zatrzymana od 0,5, a żadna ze zmian z punktów 1, 4–7 nie daje bez dopisku więcej niż 15% | reakcja pary jest potrzebna, ale prawie cała szkoda wymaga też dopisku |
| para nieswoista, a sam znacznik nie jest swoisty | o znacznikach nic nie wynika |
| wszystko inne | brak prostego wniosku, zostają zdania 1–7 |

Biegu nie powtarzamy, także gdy wniosku nie ma. Cudza zmiana też rośnie ku końcowi tekstu i stoi przy obu kopiach słowa, więc zdanie 6 nie mówi nic o dowolnym układzie.

## Opis obok, bez werdyktu
- **Zmiana pary** razy 0,5 i 1,5, w przeciwną stronę i rozłożona po równo na wszystkie słowa.
- **Osobno** neuron 90, neuron 430, cała reakcja L2.MLP, jej część wzdłuż znacznika i cała bez pary.
- **W drugą stronę, z dopiskiem:** para zatrzymana oraz odjęty sam znacznik.
- **Czy szkodzi tym samym słowom co dopisek:** korelacja po słowach, obok to samo dla kontroli.
- **Czy szkoda idzie za wpisaną zmianą:** korelacja rang szkody z sumą cudzych znaczników i osobno z sumą własnych. Obok ta sama korelacja dla kontroli, bo większa suma to też dłuższa zmiana. Z tej korelacji nie wyciągamy wniosku o przyczynie. W sztucznej sieci, w której szkodzą same znaczniki, wychodzi −0,76, a w sieci, w której szkodzi cokolwiek, +0,75.
- **Przy którym słowie szkodzi cudza zmiana:** przy słowie, z którego model kopiuje dalej (średnia z jego dwóch kopii, bo nie da się ich rozdzielić), i przy słowie do skopiowania.
- **Uwaga:** jak dużo patrzą na pierwsze miejsce i na oznaczone słowa głowice warstw 3–9, oraz punkty czterech głowic kopiowania. Oznaczone słowo: zmiana pary wzdłuż znacznika co najmniej 0,1.

## Kontrole rachunku
- zwykły bieg zgadza się z biegiem wzorcowym, a stan bez dopisku z rachunkiem, słowo po słowie
- neurony 90 i 430 razem z resztą dają cały zapis L2.MLP, z dopiskiem i bez niego
- w każdym warunku stan za warstwą 2 zmienił się dokładnie o zamówioną zmianę, a pierwsze miejsce wcale
- cała reakcja L2.MLP i dopisek dodane razem dają log odds zwykłego biegu, z dokładnością 0,02 w średniej tekstu i 0,2 przy jednym słowie
- kontrole mają przy każdym słowie długość zmiany pary
- zapis pierwszego miejsca jest taki sam we wszystkich tekstach
- nie ma liczb nieskończonych

Przy błędzie nie ma wyniku. Program sprawdziłem na ośmiu sztucznych sieciach ze znaną odpowiedzią: znaczniki, które same szkodzą; szkodzące tylko razem z dopiskiem; szkodzące tylko przy swoich słowach; para szkodząca innym kierunkiem; szkoda przez inne neurony; para pisząca tylko połowę znacznika; para szkodząca na dwa sposoby; szkoda z dowolnej zmiany tej długości.

## Koszt
36 warunków, około 4 minut według tempa czwartej próby. Limit 20 minut i 6 GB, tylko w chmurze. Jeden bieg, bez powtórki po zobaczeniu wyniku.

## Ograniczenia
- Losowe słowa w jednym małym modelu, z tokenem 0 na początku.
- Znaczniki bez dopisku to stan, który normalnie nie występuje.
- Krzywa szkody jest stroma. Mała różnica długości może dać dużą różnicę szkody.
- Tropy pochodzą z wcześniejszych wyników. Nowe są tylko teksty.

## Co zmieniły kontrole planu 1
- **„Para nie wystarcza” nie dowodzi, że potrzebny jest dopisek.** Brakować może reszty L2.MLP albo zmiana może być trochę za słaba. Teraz trzeba do tego dwóch dodatkowych liczb.
- **„Kierunek, a nie reszta zapisu” nie miało testu.** Doszła para bez części wzdłuż znacznika. Sam znacznik liczymy teraz z pary, a nie z całej L2.MLP.
- **„Swoiste” mogło wyjść, gdy kontrole same mocno szkodzą.** Doszedł próg 0,5 dla ich średniej.
- **Kontrola mogła przypadkiem być znacznikiem** albo zmieniać kierunek od słowa do słowa. Kierunek jest teraz stały, a podobne odpadają.
- **Jedna kontrola rachunku mogła unieważnić dobry bieg** przez zwykłe zaokrąglenia. Porównuje teraz log odds.
- **Korelacje czytałem zbyt pewnie.** Sieć, w której szkodzą same znaczniki, daje korelację ujemną.
- **Zdania z tabeli wypisuje program**, więc nie dobiorę ich po wyniku.

## Co zmieniły kontrole planu 2
- **Kilka zdań mogło być nieprawdziwych.** „Potrzebna jest też reszta L2.MLP” pojawiało się także wtedy, gdy para w ogóle się nie liczyła. „Nie szkodzi” pojawiało się przy małej, ale wyraźnej szkodzie.
- **Program milczał o części wyników**, na przykład o nierozstrzygniętym samym znaczniku. Teraz każde pytanie dostaje zdanie, a wniosek jest jeden.
- **„Podobnie szkodzi dowolna zmiana” wychodziło, gdy kontrole prawie nie szkodziły.** Teraz muszą szkodzić same.
- **„Przy własnych słowach” obwiniało słowa**, a zamieniany jest cały tekst.
- **Kontrola log odds patrzyła na jedno najgorsze słowo** i mogła odrzucić dobry bieg. Teraz liczy się średnia tekstu, z luźnym progiem dla słowa.
- **Pamięć:** próba na losowej sieci o prawdziwych wymiarach zajęła około 2,8 GB z wagami, przy limicie 6 GB.
