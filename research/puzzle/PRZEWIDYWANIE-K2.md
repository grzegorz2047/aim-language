# Puzzle · Przewidywanie dla K2 Horizon 3.7B

> **Zamrożone.** Treść obowiązuje od commitu, w którym pojawiło się to zdanie. Model nie był wtedy jeszcze pobrany.

Zapisane 1 stycznia 2027, **przed pobraniem wag i słownika tego modelu**. Znamy tylko jego `config.json`, kod i metadane strony: listę plików, liczbę wag, nazwy znaków początku i końca, szablon rozmowy i nazwy zbiorów treningowych. Niczego w nim nie mierzyliśmy.

**Spodziewamy się obrazu takiego jak w Nanbeige.** Powtarzanie będzie rozłożone na wiele głowic. Jedna reguła „co było potem” zastąpi je razem na powtórzonych ciągach, ale nie opisze większości z nich osobno i nie wystarczy na zwykłym tekście. Każdą z tych części osobno uważamy za bardziej prawdopodobną niż nie, ale szansę, że sprawdzą się wszystkie naraz, oceniamy tylko na około 30%.

**Obraz z puzzli:** zanim otworzymy czwarte pudełko, zapisujemy, co w nim znajdziemy. Spodziewamy się wielu elementów o podobnej roli, a nie kilku wyraźnych. Nadruki, czyli co elementy przekazują, zostawimy, a wszystkim damy ten sam kształt, czyli gdzie patrzą. Na ciągach obrazek powinien wyjść prawie taki sam, choć ten kształt dobrze pasuje do niewielu elementów. Na zwykłym tekście obrazek się nie zgodzi.

## Słowniczek

- **Głowica** to mała część modelu, która wybiera, na które wcześniejsze słowa patrzeć. **Klocek** to jedno użycie głowicy, a w K2 po prostu głowica. **Obwód** to kilka współpracujących klocków.
- **Ciągi** to losowe słowa powtórzone dwa razy. **Zysk** mówi, o ile mniej model myli się w powtórce. **Nat** to jednostka błędu.
- **Wyłączenie** zastępuje wynik klocka jego średnią, a **szkoda** to wzrost błędu po tej zmianie. **Przecięcie** usuwa tylko połączenie między klockami.
- **Naprawa** to część szkody, która znika dzięki regule. **Wierność** mówi, o ile reguła zbliża podpowiedzi do oryginału. **Zgodność** to część uwagi klocka, która pokrywa się z regułą.

## Na czym to opieramy

| Model | Liczby w modelu | Głowice | Ile zysku zabiera wybrany mały obwód |
|---|---:|---|---|
| [SmolLM2-135M](WYNIKI-SMOL-2.md) | 0,1 mld | 270 | 59%, 4 klocki |
| [LFM3-1.7B](WYNIKI-LFM3.md) | 1,7 mld | 176 i 13 warstw splotowych | 39%, 3 klocki: dwie głowice i splot, czyli część łącząca sąsiednie słowa |
| [Nanbeige4.3-3B](WYNIKI-NANBEIGE.md) | 4,2 mld | 1056, każda użyta dwa razy | 5%, 2 klocki. Najsilniejszy zestaw do 6 klocków zabrał 10,5% na tekstach roboczych |
| **K2 Horizon 3.7B** | **5,1 mld** | **1152, każda użyta raz** | **przewidujemy mniej niż 20% dla najsilniejszego zestawu do 6 klocków** |

- **Za:** im większy model, tym mniejszą część zysku zabierał mały obwód. K2 jest z tych czterech największy. Sama liczba głowic tego nie układa, bo LFM3 ma ich mniej niż SmolLM2.
- **Przeciw:** to tylko trzy modele, a Nanbeige jako jedyny przechodzi przez te same warstwy dwa razy. Jeśli to przez to powtarzanie się tam rozłożyło, K2 może mieć ważny mały obwód, jak dwa pierwsze modele.

Pomiar pokaże, czy praca może być tak rozłożona także bez dwóch przejść. Przyczyny nie udowodni, bo modele różnią się też wielkością i treningiem.

## Przewidywania

Cztery **główne** składają się na obraz z Nanbeige. Pewność to nasza ocena przed pomiarem, a nie obliczenie.

| Nr | Co przewidujemy | Spodziewana wartość | Pewność |
|---|---|---|---:|
| **P1, główne** | **Powtarzanie jest rozłożone.** Najsilniejszy ze sprawdzonych małych zestawów, do 6 klocków, zabiera mniej niż 20% zysku. | 5–18% | 70% |
| **P2** | **Większy zestaw jest ważny.** Wyłączenie 44 klocków „co było potem” zabiera co najmniej 20% zysku i szkodzi bardziej niż każdy z 20 losowych zestawów. | 25–65% | 85% |
| **P3, główne** | **Jedna reguła zastępuje je razem na ciągach.** Naprawa wynosi od 80% do 110%, a wierność co najmniej 80%. | wierność 75–95% | 60%* |
| **P4** | **Sam wzór zadziała czasem też gdzie indziej.** W co najmniej 1 z 20 losowych zestawów reguła daje naprawę albo wierność powyżej 25%. | 1–6 zestawów | 65%* |
| **P5, główne** | **Osobno reguła nie pasuje do większości.** Mniej niż 22 z 44 klocków ma zgodność co najmniej 50%, i to większą niż z regułą bez premii za powtórzenie. | 0–10 klocków | 80%* |
| **P6, główne** | **Na zwykłym tekście jedna reguła nie wystarcza.** Wierność jest niższa niż 50%. | od −10% do 30% | 85%* |
| **P7** | **Obie role są połączone.** W wybranym małym obwodzie przecięcie połączenia od „co było przede mną” do „co było potem” daje co najmniej 50% szkody z wyłączenia „co było potem”. | 60–150% | 80% |
| **P8** | **Klocki „co było potem” leżą w środku i dalej.** Z 10 klocków, które najmocniej patrzą na słowo po wcześniejszym wystąpieniu, co najmniej 7 jest w warstwach 14–28, licząc od 0 do 35. | 6–9 z 10 | 65% |

\* Przy założeniu, że P2 jest trafione. Bez tego P3–P6 nie da się trafić.

- **Że trafimy wszystkie cztery główne naraz**, oceniamy na około 30%. Bardziej prawdopodobne jest więc, że choć jednego nie trafimy.
- **P2 ma mniejszy zapas, niż się wydaje.** W Nanbeige 80 klocków zabierało 50% zysku, ale 40 klocków już tylko 27%.
- **P3 jest ryzykowne, bo liczb reguły nie dopasowujemy do K2.** W Nanbeige sama zmiana punktów za początek tekstu ze 100 na 300 obniżyła wierność na ciągach z 94% do 77%.
- **P7:** we wcześniejszych modelach przecięcie dawało 144%, 78% i 68% szkody.
- **P8:** w odpowiadającej części modelu leżało 9 z 10 takich klocków w SmolLM2 i 9 z 10 w Nanbeige, ale tylko 4 z 10 w LFM3. W Nanbeige liczymy numer warstwy od 0 do 21, tak samo w obu przejściach.
- **Naprawy na zwykłym tekście nie przewidujemy.** W Nanbeige pomyliliśmy się co do niej, a wynik wypadł na samej granicy progu.

## Co powiemy po pomiarze

- **Cztery główne trafione:** obraz z Nanbeige powtórzył się w drugim modelu, o ile przeszły też dwa dodatkowe sprawdziany reguły, C4 i C6, opisane w zasadach niżej. Jeśli któryś nie przeszedł, powiemy tylko, że trafiliśmy cztery główne przewidywania. Dwa przejścia nie są wtedy konieczne, żeby praca się rozłożyła. Nadal nie znaczy to, że reguła opisuje pojedyncze klocki.
- **P1 chybione:** w K2 mały obwód jest ważny, choć nie musi wystarczać do całego powtarzania. Sama wielkość modelu nie wystarcza więc, żeby rozłożyć pracę. Dwa przejścia Nanbeige są wtedy jednym z możliwych powodów.
- **P3 chybione:** reguła z liczbami z Nanbeige nie wystarcza w K2. Nie będziemy wiedzieć, czy zawodzi jej postać, czy tylko liczby. Podamy, który próg zawiódł.
- **P5 albo P6 chybione:** reguła jest lepszym opisem, niż sądzimy.
- **Każdy inny wynik:** podamy, ile głównych przewidywań trafiliśmy, ilu nie, a ilu nie rozstrzygnęliśmy. Nie powiemy wtedy, że obraz z Nanbeige się powtórzył.

## Czego potrzeba

- **Osobnej zgody na pobranie:** wagi 10,12 GB, słownik i mały plik `configuration_k2_horizon.py` z [rewizji `be17816c`](https://huggingface.co/IFM/K2-Horizon-3.7B/tree/be17816c7c029f94a87ffd45602019cc1dfc750c). Licencja Apache 2.0.
- **Czasu:** orientacyjnie 5–8 godzin obliczeń w chmurze. To szacunek na podstawie Nanbeige.
- **Miejsca na dysku:** do około 26 GB. Przed budową programu AIM dla K2 usuniemy roboczy program AIM dla Nanbeige, około 13 GB. Da się go odtworzyć.

---

# Dokładne zasady

Z kryteriów [pierwszej](KRYTERIA-NANBEIGE.md) i [drugiej](KRYTERIA-NANBEIGE-2.md) rundy Nanbeige bierzemy definicje i sposób liczenia, ale nie tamte oceny końcowe. O trafieniu decydują tylko P1–P8.

## Ocena

| Ocena | P1, P2, P3, P6, P7 | P4, P5, P8 |
|---|---|---|
| **Trafione** | Cały 95-procentowy przedział każdej wymaganej wielkości spełnia warunek. | Wartość spełnia warunek. |
| **Chybione** | Cały przedział choć jednej wymaganej wielkości leży poza warunkiem. | Wartość nie spełnia warunku. |
| **Nierozstrzygnięte** | Każdy inny przypadek. | Tylko gdy mówi tak reguła poniżej. |

- Wartość równa progowi spełnia „co najmniej”, a nie spełnia „mniej niż” ani „powyżej”.
- W P2 porównanie z losowymi zestawami liczymy na samych wartościach, dla obu stron na tych samych pierwszych 16 ciągach końcowych. Jeśli choć jeden losowy zestaw szkodzi tak samo albo bardziej, P2 jest chybione.
- Jeśli P2 nie jest trafione, P3–P6 są nierozstrzygnięte. Ich liczby podamy do wiadomości.
- P6 oceniamy także wtedy, gdy wyłączenie klocków nie szkodzi na zwykłym tekście. Szkodę podamy obok.
- Jeśli wyłączenie „co było potem” z obwodu P7 szkodzi mniej niż o 0,01 nata, licząc wartość, P7 jest nierozstrzygnięte.
- Jeśli dolny koniec przedziału zysku na ciągach końcowych jest niższy niż 1 nat, całe przewidywanie jest nierozstrzygnięte. Spodziewamy się 10–14 natów.
- C4, C6, C8, T0, T1, T3 i T4 z drugiej rundy policzymy do wiadomości i podamy wszystkie. W C8 słabsza połowa to tutaj miejsca 23–44, a miejsca 1–22 zostają bez zmian. Jeśli C4 albo C6 nie przejdzie, także gdy będzie nierozstrzygnięte, napiszemy to razem z wynikiem P3. Nie powiemy wtedy, że reguła zastępuje klocki ani że obraz z Nanbeige się powtórzył.

## Klocki

- **Małe zestawy (P1, P7)** wybieramy na ciągach roboczych jak w pierwszej rundzie: 20 kandydatów „co było potem”, 16 „co było przede mną”, najwyżej 98 zestawów. Liczymy wszystkie dozwolone i nie kończymy wcześniej. Do P1 idzie ten, który zabiera najwięcej zysku. Do P7 idzie ten, który wygrywa według zasad pierwszej rundy.
- **Większy zestaw (P2–P6)** to pierwsze 44 klocki w kolejności uwagi na słowie po wcześniejszym wystąpieniu, na ciągach roboczych. To 3,8% głowic, tak jak 80 z 2112 klocków w Nanbeige. Z tej samej kolejności korzysta P8.
- **Losowe zestawy (P2, P4):** 20 zestawów po 44 głowice, jeden generator z ziarnem 7. Każdy ma tyle samo głowic w tych samych warstwach, bez pierwszych 88 miejsc kolejności i bez powtórzeń w zestawie. Gdy w warstwie brakuje wolnych głowic, bierzemy wszystkie wolne. Braki uzupełniamy po przejściu wszystkich warstw, od najniższej, po jednej głowicy z najbliższej warstwy, która ma wolną, a przy remisie z wcześniejszej. Liczbę takich zamian podamy.

## Reguła

Liczby są te same co w Nanbeige: początek 100, zgodne miejsce 10, ważne słowo 1, czyli bez premii. Zostają też 2, 4 i 1/8. Niczego nie dopasowujemy.

Na nowo powstaje tylko lista pospolitych słów: 50 najczęstszych tokenów K2 w artykułach `train` 1–300, przy remisie niższy numer, bez znaku początku. Potem usuwamy `-` i `@`, ze spacją z przodu i bez niej.

## Teksty i miary

- **Ciągi:** robocze z ziarna 41 (32), końcowe z ziarna 42 (64). Budowa jak dotąd: 32 różne słowa z co najmniej 3 małych liter, każde zapisane jednym tokenem ze spacją z przodu, i te same słowa jeszcze raz.
- **Zwykły tekst roboczy**, tylko do średnich: początki artykułów `train` 1–300, jak w pierwszej rundzie.
- **Zwykły tekst końcowy:** pierwsze 48 pasujących fragmentów, po jednym z artykułu, w kolejności od 301. Pomijamy pierwsze 1280 wyrazów artykułu, czyli części rozdzielonych spacjami lub końcami linii. Resztę zamieniamy na tokeny K2 i bierzemy pierwsze 256. Odrzucamy fragment, który ma 8 kolejnych wyrazów wspólnych z `validation`, `test`, artykułami 1–300, pierwszymi 1280 wyrazami artykułów od 301. albo innym wybranym fragmentem. Jeśli będzie ich mniej niż 48, bierzemy wszystkie.
- Każdy tekst zaczyna się od jednego znaku początku K2, numer 0.
- **Gdzie mierzymy:** P1, P2, P3, P5 i P7 na 64 ciągach końcowych, losowe zestawy i P4 na pierwszych 16 z nich, P6 na końcowym zwykłym tekście, P8 na ciągach roboczych.
- **Względem czego:** naprawa odnosi się do wyłączenia 44 klocków średnią. Wierność odnosi się do łagodniejszego z dwóch wyłączeń, średnią albo zerem, na tych samych tekstach. W P4 44 wybrane klocki są wyłączone średnią, a reguła trafia w 44 losowe głowice.
- **Przedziały:** 10 000 losowań całych tekstów, ziarno 5.

**Do wiadomości** policzymy też zysk zabierany przez 6, 20, 80 i 160 najsilniejszych klocków oraz to, dokąd patrzy każdy z 44 klocków.

## Przed pomiarem i po nim

- Nasze obliczenia muszą zgodzić się z kodem autorów w FP32 na dwóch tekstach, krótkim i co najmniej 65-tokenowym: te same najlepsze podpowiedzi w każdym miejscu i różnica wyników najwyżej 0,001. Bez tego nie mierzymy.
- K2 normuje osobno dwie połowy zapisu (`layernorm_num_groups: 2`). Liczymy tak wszędzie, także przy przecinaniu połączeń i w AIM.
- Wyniki K2 mają osobne pliki. Sprawdzimy, że żaden skrypt K2 nie czyta list, kolejności ani wyborów z Nanbeige.
- Po pobraniu wolno dopisać tylko sumy kontrolne, listę pospolitych słów, wybrane klocki i skrypty. Trafią do osobnego commitu **przed otwarciem tekstów końcowych**. Przewidywań, progów i pewności nie zmieniamy.
- Pomiar końcowy robimy raz. Na końcu sprawdzimy, czy opis w AIM nie zmienia bitów w warstwach z klockami.
