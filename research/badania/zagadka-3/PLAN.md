# Zagadka 3: czy szkoda ma próg i co robią L2.H0 oraz L2.H8. Plan 3, 1.01.2027

Zgoda właściciela obejmuje plan oraz program z testami na sztucznych sieciach. **Bieg na SmolLM2 wymaga osobnej zgody.**

Plan 2 powstał po trzech niezależnych kontrolach planu 1, a plan 3 przy pisaniu programu. Zmiany są na końcu.

## Skąd pytania
Druga próba (`../claude-zagadka-2/WYNIK.md`) pokazała, że ślad tokenu 0 szkodzi kopiowaniu losowych słów, ale nie całkiem tak, jak zakładaliśmy. Trzy obserwacje powstały po wyniku:

1. Dopisek L2.H3 i L2.H8 („pary”) prawie nie szkodzi do połowy swojej wielkości, a potem szkodzi coraz mocniej.
2. Utrzymanie zwykłego zapisu L2.H0 zabiera 34% poprawy. Nie wiemy, czy ta głowica szkodzi, czy pomaga.
3. Dopisek L2.H8 pochodzi z dalszych słów, a nie z początku. Nie wiemy, czy w ogóle zależy od tokenu 0.

Każde pytanie ma **osobny werdykt**. Nie ma łącznego.

## Teksty i miary
- 64 nowe ciągi, ziarno 31007: token 0, 32 różne losowe słowa, te same słowa jeszcze raz.
- **Kopiowanie**: log odds właściwego słowa przy słowach 2–32 powtórki, plus oznacza lepsze.
- **Wielkość dopisku**: rzut zapisu głowicy na jej własny średni zapis z osobnych 32 ciągów (ziarno 31008). 1 to zwykła wielkość. Dla pary rzut na wspólny średni zapis.
- Przedziały 95% z losowania całych ciągów, te same losowania dla porównywanych wersji. „Poza zerem” znaczy, że przedział nie obejmuje zera.

**Warunek wstępny.** Wyłączenie L2.H3, L2.H8 i obu razem poprawia kopiowanie o co najmniej 1,0, poza zerem. Inaczej piszemy „nie powtórzyło się” i nie ma werdyktów. W pytaniu B liczą się tylko części z poprawą co najmniej 1,0, poza zerem. Gdy jest ich mniej niż 8 z 11, B1 i B2 nie mają werdyktu.

## Pytanie A. Jak szkoda zależy od wielkości dopisku?
Zapis pary przy dalszych słowach mnożymy przez 0; 0,125; …; 1,5 (13 wartości).

**A1. Powtórka (bez werdyktu).** Podajemy, jaka część zwykłej szkody powstaje przy połowie dopisku. Ostatnio 10%, a zależność liniowa dałaby 50%. Mały udział nie dowodzi progu. Może też znaczyć, że kopiowanie osiągnęło swój sufit.

**A2. Czy pojedyncze słowa psują się skokiem.** Średnia z wielu skoków wygląda gładko, więc patrzymy na każde słowo osobno. Dopasowujemy krzywą szkody, która nie maleje, i liczymy, jaka część szkody przypada na jej największy krok o 0,125. Bierzemy słowa, którym dopisek od 0 do 1,5 szkodzi o co najmniej 5. Gdy jest ich mniej niż połowa, nie ma werdyktu.
- **skok**: cały przedział mediany od 0,5 w górę. Większość szkody mieści się wtedy w około 0,25 dopisku.
- **bez skoku**: cały przedział do 0,35. Nie wyklucza to progu, po którym szkoda rośnie stopniowo.
- inaczej **nierozstrzygnięte**

Werdykt mówi o typowym słowie. Obok podajemy, jaka część słów ma krok co najmniej 0,5.

**A3. Jak łączą się dwa dopiski.** Osobno mnożymy zapis H3 i H8 przez 0; 0,5; 1; 1,5. Na 12 układach z różnymi mnożnikami porównujemy siedem zasad: liczy się suma, większy, mniejszy, tylko H3, tylko H8, każdy szkodzi osobno albo potrzebne są oba (jeden sam nie szkodzi). Każda przewiduje wynik z krzywej A1.
- **nazwa zasady**: jej błąd jest mniejszy od błędu każdej innej zasady, poza zerem, i wynosi najwyżej 5% rozpiętości
- inaczej **nierozstrzygnięte**. Podajemy wtedy, które zasady są lepsze od sumy.

**A4. Gdzie szkoda się wygina (opis).** Zaraz po głowicach warstwy 2, przed jej MLP, zmiana jest z budowy liniowa. Od tego MLP w górę sprawdzamy, czy to, co **dokłada** każda uwaga i każde MLP, przy połowie dopisku jest połową. Dla czterech głowic kopiujących podajemy też wynik przed softmaxem: miejsce do skopiowania minus początek. Jeśli on rośnie liniowo, wygięcie to sufit kopiowania.

## Pytanie B. Co robi L2.H0?

**B1. Czy niesie istotną część drogi.** Dzielimy głowice warstwy 2 na trzy grupy: para, H0 i sześć pozostałych. Przy każdej z 11 części wyłączonych w pierwszym miejscu utrzymujemy zwykły zapis każdego z 8 podzbiorów tych grup. Udział grupy to jej średni wkład po wszystkich kolejnościach, liczony jako suma po częściach dzielona przez sumę ich całej poprawy.
- **niesie**: dół przedziału H0 co najmniej 0,15. **nie niesie**: góra najwyżej 0,10. Inaczej nierozstrzygnięte.
- **trzy głowice wystarczają**: utrzymanie H0, H3 i H8 razem zabiera co najmniej 0,7 poprawy (dół przedziału). **nie wystarczają**: góra poniżej 0,7.
- Udziały dla każdej części osobno podajemy w tabeli, bez werdyktu.

**B2. Jaką ma rolę.** Przy dalszych słowach: wyłączamy H0, wyłączamy H0 razem z parą oraz wstawiamy jej zapis z przebiegu z wyłączoną częścią (średnia po częściach). „Skutek” to co najmniej 0,5, poza zerem.

| Wyłączenie H0 | Wstawienie zmienionego zapisu | Werdykt |
|---|---|---|
| poprawia | poprawia | **hamulec** |
| pogarsza | poprawia, a zapis H0 jest większy niż zwykle | **pomocnik** |
| pogarsza | poprawia, a zapis H0 jest mniejszy niż zwykle | **mieszana** |
| inaczej | | nierozstrzygnięte |

Zmiana wielkości zapisu H0 liczy się od 0,05, poza zerem.

Gdy przy wyłączonej parze skutek wyłączenia H0 jest mniejszy niż 0,5 (cały przedział), dopisujemy „działa tylko razem z dopiskiem pary”.

## Pytanie C. Skąd L2.H8 bierze dopisek?

- **Ślad z drugiej ręki**: token 0 zmienia dalsze słowa już w warstwach 0–1, a H8 zbiera to stamtąd.
- **Stałe tło**: H8 pisze to samo niezależnie od tokenu 0. Wyłączenie jej pomaga tylko dlatego, że razem z H3 daje za dużo.

**C1. Czy dopisek zależy od tokenu 0.** Te same słowa poprzedzamy zwykłym słowem i mierzymy, ile zostaje z dopisku H8. Mierzymy sam zapis, nie kopiowanie. Przy tak stromej krzywej połowa dopisku daje już 71% poprawy, więc kopiowanie pokazałoby zależność tam, gdzie połowa jest tłem.
- **zależy**: zostaje najwyżej 0,3. **tło**: od 0,7 do 1,3. **po części**: między 0,15 a 0,85. Liczy się cały przedział. Inaczej nierozstrzygnięte.
- Obok podajemy to samo dla H3 oraz zmianę kopiowania po wstawieniu każdego z tych zapisów.

**C2. Którędy.** Tylko gdy C1 nie mówi „tło”, a ubytek dopisku jest poza zerem. Do zapytań, kluczy i wartości H8 podstawiamy stan z tekstu o zwykłym początku: tylko w pierwszym miejscu albo tylko przy dalszych słowach. Całość to ubytek dopisku z C1.
- **z drugiej ręki**: dalsze słowa dają co najmniej 0,7 ubytku, pierwsze miejsce najwyżej 0,3. **przez początek**: odwrotnie. **obiema drogami**: każda z połówek daje co najmniej 0,15. Liczy się cały przedział. Inaczej nierozstrzygnięte.

**C3. Z których miejsc (opis).** Wielkość dopisku H8 dzielimy na pierwsze miejsce, bieżące słowo, poprzednie i wcześniejsze.

## Kontrole programu
Program pisze CHECKS OK albo FAILED. Przy FAILED nie ma wyniku. Sprawdza, czy:
- własny przebieg równa się przebiegowi debuggera, a utrzymanie zwykłego zapisu dziewięciu głowic niczego nie zmienia
- układy z równymi mnożnikami 0; 0,5 i 1,5 leżą na krzywej
- zmiana przed MLP warstwy 2 jest liniowa
- udziały trzech grup sumują się do skutku całej warstwy
- podstawienie obu połówek w C2 daje zapis H8 z drugiego tekstu, a kawałki z C3 dają cały zapis
- nie ma liczb nieskończonych

Testy potrzebują sztucznych sieci, w których każdy werdykt powinien wyjść: szkoda liniowa, skok w innym miejscu dla każdego słowa, dwa dopiski działające osobno, H0 jako hamulec i jako pomocnik, H8 ze stałym tłem oraz H8 ze śladem z drugiej ręki.

## Koszt
131 warunków i kilka przebiegów kontrolnych, czyli około 14 minut na podobnej maszynie. Około połowy warunków ma już gotowy kod. Limit 40 minut i 6 GB. Program nie zaczyna, gdy prognoza przekracza 35 minut. Jeden bieg, bez powtórki po zobaczeniu wyniku. Gdy limit go przerwie, pełne bloki po 32 teksty podajemy jako opis, bez werdyktów.

## Krok 0, do osobnej decyzji
Surowe wyniki drugiej próby są tylko w tamtej sesji w chmurze. Bez uruchamiania modelu dałyby przedział dla A1, podział dopisku między H3 i H8 oraz pierwszy obraz udziału H0 w każdej części. Nie zastąpią próby na nowych tekstach i nie zmienią progów w tym planie.

## Ograniczenia
- Losowe słowa w jednym małym modelu. Nie wiadomo, czy to samo dotyczy zwykłych zdań.
- Mnożenie i przenoszenie zapisów tworzy stany, które normalnie nie występują.
- Głowice i części wybrano po wynikach dwóch prób. Nowe są tylko teksty.
- „H0 niesie część drogi” nie znaczy, że to osobna droga. Może zasilać ten sam dopisek co para.
- Plan nie wyjaśni, czemu token 0 bez swojego dopisku pomaga kopiowaniu.

## Co zmienił program (plan 3)
- **C1 i C2 miały nazwę dla każdego wyniku.** „Po części” i „obiema drogami” wychodziły też wtedy, gdy przedział był zbyt szeroki albo w ogóle nie dał się policzyć. Teraz obie nazwy mają własne granice.
- **A3 było łagodniejsze dla zasad innych niż suma.** Mogły wygrać mimo błędu ponad 20% rozpiętości. Teraz wszystkie mają te same wymagania.
- **A3 mogło ogłosić sumę, gdy potrzebne są oba dopiski naraz.** Na tak stromej krzywej granica 10% przepuszczała to w 37 z 40 prób. Doszła siódma zasada, a granica spadła do 5%.
- **Zatrzymanie w połowie.** Program trzymał w pamięci zapisy wszystkich 13 wielkości i przekroczyłby własny limit 6 GB w drugim bloku.
- **B2 i C1** nazywały znikomą zmianę wielkości oraz dopisek dwa razy większy bez tokenu 0. Doszły granice.

## Co zmieniły kontrole planu 1
- **C1 mierzyło kopiowanie.** Głowica z połową stałego tła dostałaby werdykt „zależy”. Teraz liczy się sam dopisek.
- **A3 przepuszczało prawie wszystko.** Nawet stała liczba dla każdego układu miała błąd w granicy 20%. Teraz zasady konkurują ze sobą.
- **A2 myliło szum ze skokiem**, a próg bez skoku z gładką krzywą. Doszło wygładzenie, minimum szkody i nowe nazwy werdyktów.
- **A1 miało werdykt znany z góry.** Została powtórka.
- **A4 zakładało liniowość w złym miejscu.** MLP warstwy 2 widzi dopisek wcześniej. Kontrola rachunku w tamtej postaci unieważniłaby cały bieg.
- **B2 nie rozróżniało roli mieszanej** i nie mówiło, jak połączyć 11 części.
- **B3 wypadło.** Przewidywanie wynikało z samego kształtu krzywej. Została tabela.
