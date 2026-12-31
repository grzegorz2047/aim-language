# Głowice 17/4 i 17/5 · Zasady zapisane przed pomiarem

Zapisane 31 grudnia 2026, **przed otwarciem nowych ciągów**. Po zamrożeniu nie zmieniamy progów, kodu ani ciągów.

**Stan: szkic. Pomiar nie ruszył.** Progi zapisano przed próbą na znanych ciągach.

Zapis 17/4 oznacza warstwę 17 i głowicę 4, licząc od zera.

- **A** = 16/0.
- **B** = 17/3, 18/6 i 18/7.
- **H** = 17/4, 17/5 albo obie razem. Wszystkie trzy zestawy są równorzędne.

17/4 i 17/5 liczą się równolegle z 17/3 i przed warstwą 18. Nie mogą więc zareagować na wyłączenie B. Dlatego piszemy **„równoległa droga”**, a nie „zapas” ani „przejmuje”. Reakcji można szukać dopiero od warstwy 19.

## Co już wiadomo

Pomysł wziął się z poprzedniego testu na ciągach o ziarnie 31. Dołączenie 17/4 do wyłączonego B dodało tam 0,60 nata, a 17/5 około 0,27 nata. Przy wyłączaniu zerem 17/5 wypadła mocniej niż 17/4. 17/4 wybrano po zobaczeniu tych liczb, więc tamten wynik niczego nie potwierdza.

## Pytania

| | Pytanie | Werdykt |
|---|---|---|
| **P1a** | Czy H niesie kopiowanie obok B, gdy A działa? | tak, słabo, nie, nierozstrzygnięte |
| **P1b** | Czy B i H razem szkodzą bardziej, niż wynika z dodania ich logitów? | tak, nie, odwrotnie, nierozstrzygnięte |
| **P2** | Czy to, co niesie H, zależy od A? Czy znika bez A? | zależy, nie zależy, nierozstrzygnięte; osobno „znika” |
| **P3** | Które głowice od warstwy 19 zmieniają wkład w kopiowane słowo po wyłączeniu B? | tylko opis |

**P1 jest rozbite na dwie części, inaczej niż w zleceniu.** Zlecenie wskazywało jako główną miarę odchylenie od sumy logitów (niżej S). Ta miara nie odpowiada jednak na pytanie, czy H niesie kopiowanie. Droga całkowicie niezależna od B dodaje swoje logity zawsze tak samo. S wynosi wtedy dokładnie zero, choć bez H kopiowanie wyraźnie słabnie. Sprawdza to test na sztucznych liczbach. Dlatego:

- P1a opiera się na udziale w natach **i** na marginesie logitów. Margines nie ma krzywizny softmaxu, więc też chroni przed pomyleniem drogi z samym kształtem błędu.
- P1b używa S i mówi o współdziałaniu, a nie o samym istnieniu drogi.

| P1a | P1b | Jak to nazwiemy |
|---|---|---|
| tak albo słabo | nie | równoległa droga, która dodaje się do B |
| tak albo słabo | tak | równoległa droga, której brak waży więcej, gdy nie ma B |
| tak albo słabo | odwrotnie | równoległa droga, która częściowo pokrywa się z B |
| nie | dowolne | H nie jest wyraźną drogą kopiowania na tych ciągach |

## Ciągi

Każdy ciąg ma znak początku i 64 słowa. Mierzymy przewidywanie słów od 2. do 32. drugiej połowy.

- **Z powtórką:** 32 różne losowe słowa i te same 32 słowa jeszcze raz. Budowa jak poprzednio.
- **Bliźniak bez powtórki:** ta sama druga połowa, a w pierwszej 32 inne słowa. Mierzone słowa i ich sąsiedzi są więc identyczne. Brakuje tylko tego, co można skopiować.
- **Dawcy:** osobne ciągi bez powtórki, po jednym dla każdej pary bliźniaków.

| Co | Ziarna | Liczba |
|---|---|---|
| Robocze, do średnich | 1 i 35 | 32 pary |
| Znane, do próby kodu i mocy | 31 i 36, dawcy 37 i 38, przydział 39 | 64 pary |
| **Nowe** | 41 i 47, dawcy 43 i 44, przydział 45 | 256 par |

Znane ciągi nie wejdą do wyniku.

## Wyłączanie

1. **Średnia.** Wynik głowicy zastępuje średnia dla tej pozycji z ciągów roboczych. Dla powtórki jest to ta sama średnia co poprzednio, a dla bliźniaków średnia z ciągów bez powtórki. Inaczej wstawialibyśmy im ślad powtórki, której nie mają.
2. **Dawca.** Wynik tej samej głowicy z ciągu dawcy, z tego samego miejsca. Wszystkie wyłączone głowice biorą wynik od tego samego dawcy.

„Tak”, „słabo”, „nie”, „zależy”, „nie zależy” i „znika” wymagają zgody obu sposobów. **Zero** liczymy tylko dla ciągów z powtórką i tylko jako opis.

## Miary

D to wzrost średniego błędu w natach. M to margines: logit właściwego słowa minus logit jednego konkurenta. Konkurent to najlepsze niewłaściwe słowo w danym miejscu w przebiegu bez zmian. Dalej się nie zmienia.

| Miara | Wzór |
|---|---|
| **U**, udział w natach | (D(B+H) − D(B)) / (D(A+B) − D(B)) |
| **V**, udział w marginesie | (M(B) − M(B+H)) / (M(B) − M(A+B)) |
| **S**, ponad sumę logitów | błąd po wyłączeniu B+H minus błąd z logitów z(B) + z(H) − z(bez zmian) |
| **V bez A** | (M(A+B) − M(A+B+H)) / (M(B) − M(A+B)) |
| **S bez A** | błąd po wyłączeniu A+B+H minus błąd z logitów z(A+B) + z(A+H) − z(A) |

**W ocenie każda miara to różnica: ciąg z powtórką minus bliźniak.** Przy U i V różnica jest w liczniku, a mianownik pochodzi z ciągów z powtórką. Kontrola bez powtórki jest więc częścią zasady, a nie osobną tabelą. Oba rodzaje podajemy też osobno. Jeśli V dla samych bliźniaków nie mieści się między −0,10 a 0,10, napiszemy, że H działa też poza kopiowaniem.

**S usuwa nieliniowość softmaxu, ale nie usuwa nieliniowości normalizacji i dalszych warstw.** Dodatni wynik nie dowodzi więc mechanizmu.

## Progi

| Werdykt | Warunek dla obu sposobów wyłączania |
|---|---|
| P1a „tak” | dolny koniec U i V co najmniej 0,25 |
| P1a „słabo” | dolny koniec U i V co najmniej 0,10, ale nie „tak” |
| P1a „nie” | górny koniec U i V poniżej 0,10 |
| P1b „tak” | dolny koniec S co najmniej 0,10 nata |
| P1b „odwrotnie” | górny koniec S co najwyżej −0,10 nata |
| P1b „nie” | cały przedział S między −0,10 a 0,10 nata |
| P2 „zależy” | dolny koniec V − V bez A co najmniej 0,10 |
| P2 „nie zależy” | cały przedział V − V bez A między −0,10 a 0,10 |
| P2 „znika” | „zależy”, a cały przedział V bez A leży między −0,10 a 0,10 |

- **„Nie”** znaczy: efekt jest na pewno mniejszy od najmniejszego, który uznajemy za wart uwagi. Nie znaczy: efekt jest zerowy.
- **„Nierozstrzygnięte”** znaczy: przedział przecina próg albo sposoby wyłączania lub miary się nie zgadzają. Taki wynik nie przemawia za żadną stroną.
- Gdy dolny koniec któregoś mianownika jest poniżej 0,3, P1a jest „nierozstrzygnięte”, bo nie ma czego dzielić.
- P2 sprawdzamy tylko wtedy, gdy P1a daje „tak” albo „słabo”. S − S bez A ma ten sam próg co S. Podajemy je obok P2.

**Skąd te liczby.** 0,25 i 0,10 to progi poprzedniego testu, ustalone, zanim ktokolwiek zobaczył liczby dla 17/4 i 17/5. Jedna czwarta tego, co daje dołączenie A, to droga warta osobnego opisu. Poniżej jednej dziesiątej opis obwodu bez H traci niewiele. 0,10 nata zmienia szansę właściwego słowa średnio o jedną dziesiątą.

## Porównanie z innymi głowicami

- **17/4 i 17/5 osobno:** z 17/0, 17/1, 17/2, 17/6, 17/7 i 17/8.
- **Para:** z 15 parami tej warstwy, w których nie ma ani 17/4, ani 17/5.

Porównanie jest parowane, na tych samych ciągach. H **„wyróżnia się”** tylko wtedy, gdy przedział różnicy leży powyżej zera dla każdego porównania i obu sposobów. Dla P1a porównujemy margines, a dla P1b miarę S. Bez tego przy werdykcie dopisujemy, że H się nie wyróżnia.

Parę porównujemy też z 12 parami, w których jest jedna z tych głowic. To pokaże, czy para daje więcej niż jedna z nich. Ta część nie zmienia werdyktu.

## Przedziały i liczba porównań

- 20 000 losowań całych ciągów ze zwracaniem, ziarno 46. Bliźniak, dawca i wszystkie zestawy jednego ciągu idą razem.
- Werdyktów jest dziewięć: trzy zestawy H razy P1a, P1b i P2. Każdy używa przedziału o poziomie **1 − 0,05/9, czyli 99,44%**.
- W jednym werdykcie warunki muszą zajść wszystkie naraz, także wobec każdej innej głowicy. Dodatkowa poprawka nie jest więc potrzebna.
- Zwykłe przedziały 95% podajemy obok. Nie wpływają na werdykt.

## Szansa wykrycia

Do uzupełnienia po próbie na znanych ciągach.

## P3: późne głowice

Dla każdej z 99 głowic warstw 19–29 liczymy, ile wprost dokłada do marginesu, przed wyłączeniem B i po nim. Skala końcowej normalizacji pochodzi z przebiegu bez zmian, żeby było widać zmianę samej głowicy. Podajemy zmianę dla obu rodzajów ciągów i obu sposobów. Bez progu i werdyktu.

Zmieniony wkład nie dowodzi, że głowica „przejmuje” pracę B. Może tylko dostawać inny stan na wejściu.

## Zamrożone sumy

Do uzupełnienia razem z zamrożeniem.

## Czego wynik nie powie

- Dotyczy tylko powtórzonych ciągów losowych słów. O zwykłym tekście nie mówi nic.
- Bez A i B zostaje mało kopiowania. „Znika” może więc znaczyć, że nie było już czego stracić, a nie tylko, że H czyta zapis A.
- Margines nadal zawiera nieliniowość normalizacji i dalszych warstw.
- Średnie do wyłączania pochodzą z 32 ciągów, a przedziały tej niepewności nie obejmują.
- „Wyróżnia się” dotyczy tylko warstwy 17. Innych warstw nie sprawdzamy.
- P2 nie ma porównania z innymi głowicami.

## Jak uruchomić

```bash
python research/debugger/checks/glowice_17.py pomiar
```

```bash
python research/debugger/checks/glowice_17.py ocena
```

Program odmówi pomiaru, gdy nie zgadza się któraś z sum, zasady nie mają wypchniętego commita albo wynik już istnieje. Każde otwarcie nowych ciągów zapisuje się w `wynik-17-starty.json`. Przerwany pomiar wolno dokończyć tylko tym samym kodem. Przed końcem program nie pokazuje wyników.
