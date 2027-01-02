# Zagadka 6: czy znaczniki psują kopiowanie przez to, gdzie patrzą głowice. Plan 2, 2.01.2027

**Pytanie:** czy szkoda zniknie, gdy głowice warstw 3–9 będą patrzeć tak, jakby zmiany nie było. **To tylko plan.** Program i bieg wymagają osobnych zgód. Plan 2 powstał po niezależnej kontroli, zmiany są na końcu.

## Skąd pytanie
Z piątej próby i jej zapisu:
- Reakcja neuronów 90 i 430 („para”) wpisana bez dopisku szkodzi. Głowice warstw 3–9 patrzą wtedy średnio mniej na pierwsze miejsce, a wszystkie 63 patrzą więcej na oznaczone słowa.
- Równie długie zmiany w 16 innych kierunkach szkodzą mocniej, a średnia uwaga prawie się nie rusza. Ruszają się za to pojedyncze głowice.

To tylko dwie rzeczy widziane obok siebie. Nie wiadomo, czy zmiana uwagi jest drogą szkody, czy jej skutkiem ubocznym.

## Próba
64 nowe ciągi, ziarno 31013: token 0, 32 losowe słowa i te same słowa jeszcze raz. Miara jak poprzednio: log odds właściwego słowa przy słowach 2–32 powtórki. **Szkoda** to spadek wobec biegu bez dopisku. Przedziały 95% z losowania całych ciągów.

**Zmiany:**
- dopisek, czyli dopisek L2.H3 i L2.H8 razem z całą odpowiedzią L2.MLP na niego, dodane za warstwą 2. Piąta próba sprawdziła, że to daje zwykły bieg
- para
- para razy 1,5. W piątej próbie jej szkoda (1,2 dopisku) była bliższa szkodzie kontroli (1,5) niż szkoda samej pary (0,57)
- 16 kontroli o długości pary, z **nowo wylosowanymi** kierunkami: 8 z zapisu innych neuronów, 8 losowych. Zasady losowania jak w piątej próbie

**Każda zmiana w trzech biegach:**

| Bieg | Zmiana za warstwą 2 | Gdzie patrzą głowice warstw 3–9 |
|---|---|---|
| swobodny | jest | jak im wyjdzie |
| **uwaga zatrzymana** | jest | dokładnie jak w biegu bez dopisku na tym samym tekście |
| **sama uwaga** | nie ma | dokładnie jak w biegu swobodnym z tą zmianą |

Zatrzymujemy tylko to, **gdzie** głowica patrzy, czyli wagi po softmaxie, dla wszystkich miejsc. To, **co** stamtąd odczytuje, liczy się dalej swobodnie. Pozostałe warstwy i wszystkie MLP też działają swobodnie.

## Pytania
Dla każdej zmiany, zawsze wobec **jej własnej** szkody z biegu swobodnego:
1. **Ile szkody znika,** gdy uwaga jest zatrzymana?
2. **Ile szkody powstaje** od samej uwagi?

Dla kontroli liczymy średnią szkodę z 8 kierunków i dopiero z niej udział, osobno dla obu rodzajów.

Odpowiedzi:
- **co najmniej połowa**: cały przedział od 0,5
- **od 15% do połowy**: cały między 0,15 a 0,5
- **najwyżej 15%**: cały do 0,15. Gdy cały leży poniżej −0,15, dopisujemy „a nawet w drugą stronę”
- inaczej **nierozstrzygnięte**

**Warunek wstępny:** w biegu swobodnym dopisek szkodzi co najmniej o 1,0, a para, para razy 1,5 i obie średnie kontroli co najmniej o 0,5, zawsze z przedziałem powyżej zera. Bez tego nie ma zdania, które korzysta z tej zmiany.

## Dwa zdania z wynikiem
Nie ma jednego wniosku, który mógłby przepaść przez jeden warunek. Są dwa zdania, niezależne od siebie.

### Zdanie 1: znaczniki
Dotyczy pary. Dla pary razy 1,5 program wypisuje takie samo zdanie obok. Gdy odpowiedzi się różnią, mówi o tym wprost.

| Zatrzymana uwaga zabiera | Sama uwaga daje | Zdanie |
|---|---|---|
| co najmniej połowę | co najmniej połowę | zmiana patrzenia w warstwach 3–9 jest potrzebna do co najmniej połowy szkody i sama daje co najmniej połowę |
| co najmniej połowę | najwyżej 15% | zmiana patrzenia jest potrzebna, ale szkodzi dopiero razem z tym, co zapisały znaczniki |
| najwyżej 15% | co najmniej połowę | zmiana patrzenia wystarcza, ale znaczniki szkodzą też bez niej |
| najwyżej 15% | najwyżej 15% | gdy reszta sieci działa swobodnie, zmiana patrzenia w warstwach 3–9 ani nie jest potrzebna, ani sama nie szkodzi bardziej niż w 15% |
| pozostałe | pozostałe | obie odpowiedzi podane wprost, bez dalszego wniosku |

### Zdanie 2: znaczniki a inne zmiany
Od części zabranej parze odejmujemy część zabraną kontrolom. Osobno dla obu rodzajów, a potem tak samo dla pary razy 1,5:
- **bardziej przy znacznikach**: cały przedział od 0,15, we wszystkich czterech porównaniach
- **podobnie**: cały między −0,15 a 0,15, we wszystkich czterech
- **bardziej przy innych zmianach**: cały do −0,15, we wszystkich czterech
- inaczej **nierozstrzygnięte**

O **różnych drogach** mówimy tylko wtedy, gdy wyszło „bardziej przy znacznikach”, parze zatrzymana uwaga zabiera co najmniej połowę, a kontrolom obu rodzajów najwyżej 15% i sama uwaga z kontroli też daje najwyżej 15%. Bez tego ostatniego kontrole mogłyby mieć dwie drogi, z których każda wystarcza.

Przy zdaniu 2 zawsze stoi, w ilu z 16 kierunków zatrzymana uwaga zabiera co najmniej połowę. To średnie z 64 tekstów, bez przedziałów i bez wpływu na wynik.

Dopisek dostaje własne zdanie według tabeli 1. To od niego zaczęła się zagadka, ale działa też innymi drogami niż para.

## Osobne pytanie: L16.H0
W piątej próbie ta głowica kopiowania traciła punkty przy parze (0,97), a przy kontrolach prawie nie (0,04 i 0,19). Zauważyłem to po fakcie, więc tu sprawdzam z góry. Liczymy średni spadek z 8 kierunków jako część spadku przy parze. Spadek przy parze musi wynosić co najmniej 0,3, z przedziałem powyżej zera, inaczej nie ma odpowiedzi.
- **potwierdzone**: cały przedział do 0,5, w obu rodzajach
- **niepotwierdzone**: cały przedział od 0,5, choć w jednym rodzaju
- inaczej **nierozstrzygnięte**

„Potwierdzone” znaczy tylko „średnio z 8 kierunków słabnie najwyżej w połowie tak mocno”. W piątej próbie 3 z 16 kierunków dały więcej niż połowę, więc ich liczba zawsze stoi obok. Ta odpowiedź nie wchodzi do zdań 1 i 2.

## Opis obok, bez werdyktu
- **Która warstwa:** para z uwagą zatrzymaną tylko w jednej z warstw 3–9, siedem biegów.
- **Dalsze warstwy:** para z uwagą zatrzymaną w warstwach 10–15 i osobno we wszystkich od 3 do 29. To drugie pokaże, czy szkoda w ogóle potrzebuje zmiany patrzenia.
- Każdy z 16 kierunków osobno.
- Punkty czterech głowic kopiowania w każdym biegu.
- Przesunięcie uwagi na pierwsze miejsce i na oznaczone słowa, żeby sprawdzić, czy wynik z piątej próby się powtarza.

## Kontrole rachunku
- bieg bez dopisku z zatrzymaną własną uwagą daje dokładnie to samo co bez zatrzymywania
- bieg swobodny z parą i jeden z kontrolą, w którym wpiszemy ich własną uwagę, też się nie zmieniają
- zatrzymana uwaga równa się uwadze policzonej drugi raz ze stanu bez dopisku, a „sama uwaga” się od niej różni. Porównanie tablicy z jej własną kopią nie wykryłoby pomyłki warunku albo tekstu
- kilka biegów z zatrzymaniem i samą uwagą liczy też starsza funkcja z pierwszej próby (`Net.run(hold=…)`)
- w warstwach bez zatrzymania uwaga liczy się na nowo
- wagi każdego miejsca sumują się do 1 i nie patrzą w przód
- stan za warstwą 2 zmienił się dokładnie o zamówioną zmianę, a przy „samej uwadze” wcale
- reszta jak w piątej próbie: długość kontroli, zgodność z biegiem wzorcowym, brak liczb nieskończonych

Przy błędzie nie ma wyniku. Program sprawdziłbym najpierw na sztucznych sieciach ze znaną odpowiedzią. Szkoda: tylko przez uwagę, tylko obok niej, dopiero gdy działają obie drogi, gdy wystarczy jedna z dwóch, przez uwagę tylko przy otwartej drugiej drodze, oraz stroma krzywa szkody, w której uwaga wnosi około 30%.

## Koszt
Około 69 biegów sieci na tekst, czyli około 9 minut według tempa piątej próby. Limit 20 minut i 6 GB, tylko w chmurze. Jeden bieg, bez powtórki po zobaczeniu wyniku.

## Ograniczenia
- Zmiana wpisana przy starej uwadze to stan, który normalnie nie występuje.
- Odpowiedzi dotyczą tylko warstw 3–9. Szkoda może iść przez uwagę dalszych warstw.
- „Zmiana patrzenia” obejmuje też to, co w warstwach 4–9 wywołały wcześniejsze odczyty i MLP.
- „Potrzebna” nie znaczy „największa”. Przy stromej krzywej szkody droga, która wnosi jedną trzecią zmiany, może być potrzebna do ponad połowy szkody.
- Przedziały dotyczą tekstów, a nie wyboru 16 kierunków.
- Szkoda nie rośnie równo ze zmianą. Dlatego para występuje też w wersji razy 1,5.
- Losowe słowa w jednym małym modelu, z tokenem 0 na początku.

## Co zmieniła kontrola planu 1
- **„W większej części przez uwagę” nie wynikało z reguły.** Zatrzymanie pokazuje, że coś jest potrzebne, a nie że jest główną drogą. Każde zdanie korzysta teraz z obu odpowiedzi.
- **„Drogi są różne” mogło wyjść fałszywie,** gdy kontrole mają dwie drogi i każda wystarcza. Doszedł warunek na samą uwagę z kontroli.
- **„Skutek uboczny” było za mocne.** Zdanie mówi teraz tylko, co zmierzono.
- **Jeden wniosek łatwo przepadał.** Dwa niezależne zdania dają odpowiedź także przy wynikach pośrednich i ujemnych.
- **Warunek na pojedyncze kierunki nie blokuje już wyniku.** W poprzednim liczeniu podobny warunek zatrzymał wniosek.
- **Kontrole rachunku porównywały tablicę z jej kopią.** Doszło niezależne liczenie.
- **Poprawiłem zdanie o piątej próbie.** Dla pierwszego miejsca znana jest tylko średnia, a nie każda z 63 głowic.
