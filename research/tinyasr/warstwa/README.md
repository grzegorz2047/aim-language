# Pierwsza warstwa kodera TinyASR zapisana w AIM

**Udało się. Program AIM daje na 48 wejściach te same bity co oryginalna warstwa.** Wstawiony do całego kodera w jej miejsce też niczego nie zmienia: wyjście kodera jest identyczne co do bitu dla 32 dźwięków.

Dotyczy to jednej z 15 warstw i 1 sekundy dźwięku. **Nie sprawdzono prawdziwej mowy.** Wejścia pochodzą ze sztucznych dźwięków, takich jak cisza, impulsy, tony i szumy, oraz z losowych tabel.

- [`warstwa_kodera.aim`](warstwa_kodera.aim): program do czytania, najlepiej od końca
- [`KRYTERIA.md`](KRYTERIA.md): warunki zapisane przed porównaniem
- [`wyniki.json`](wyniki.json) i [`co_widac.json`](co_widac.json): liczby z tego raportu

## Co robi warstwa

Dostaje i oddaje tabelę tej samej wielkości: 46 ramek po 192 liczby. Nie zamienia dźwięku na litery. Poprawia opis każdej ramki, korzystając z pozostałych. Prawie każda część liczy poprawkę i dodaje ją do tabeli, więc wcześniejszy opis nie ginie.

| Kolejność | Część | Co robi | Skąd bierze dane | Wyuczonych liczb |
|---:|---|---|---|---:|
| 1 | Wzorzec uwagi | Dla każdej ramki ustala, jaki udział mają mieć pozostałe. Ocena składa się z dopasowania treści i z odległości w czasie. Powstają cztery takie wzorce, zwane głowicami | wszystkie ramki | 53 264 |
| 2, 6, 10 | Trzy bloki mnożenia | Rozszerzają opis do 384, 512 lub 640 liczb, każdą z nich przepuszczają przez krzywą w kształcie kolanka i zwężają do 192. Bez kolanka kilka takich mnożeń dałoby się zastąpić jednym | tylko ta sama ramka | 591 936 |
| 3 | Zbieranie z bramką | Przenosi treść między ramkami według pierwszego wzorca. Bramka i mnożnik zmieniają siłę i znak przenoszonych liczb | wszystkie ramki | 111 216 |
| 4, 8 | Dwa zwykłe zbierania | Przenoszą treść według wszystkich czterech wzorców | wszystkie ramki | 37 344 |
| 5, 9 | Dwa bloki splotu | W każdym bloku są dwa sploty. Jeden patrzy na ramkę i 15 wcześniejszych, drugi na ramkę, 15 przed nią i 15 po niej. Wyniki się dodają. Każda kolumna ma własne filtry | sąsiednie ramki | 264 960 |
| 7, 11 | Mieszanie i wyrównanie | W połowie i na końcu łączą nowy opis z tym, co weszło do warstwy. Przed ostatnim mieszaniem każda ramka jest dzielona przez miarę tego, jak daleko leży od wyuczonego poziomu odniesienia | ta sama ramka | 577 |

Razem **1 059 297 wyuczonych liczb**. Ponad połowa jest w blokach mnożenia. Wzorzec uwagi jest liczony raz, a używany trzy razy.

## Co jest zrozumiałe, a co nie

**Wynika z budowy**, więc można to przeczytać w programie:

- które działania i w jakiej kolejności się wykonują, skąd ramka bierze dane i jak daleko sięga splot
- że udziały w każdym wierszu uwagi sumują się do 1
- skąd bierze się tabela położeń: to wzór, a nie nauka

**Wynika z wag i da się policzyć:**

- Wagi obejścia mówią, ile nowego opisu wchodzi. W połowie warstwy to od 34% do 98% zależnie od kolumny, zwykle 85%. Na końcu od 27% do niemal 100%, zwykle 63%. Warstwa nie zastępuje więc opisu w całości.
- Siła splotu patrzącego w obie strony jest dobrana osobno dla każdej kolumny i dla 31 ramek od każdego końca nagrania. Przy 46 ramkach dotyczy to każdej ramki. Pojedyncza poprawka daje zwykle mnożnik bliski 1, ale skrajne sięgają od −0,7 do 2,5.
- Na próbnych dźwiękach średnia odległość, z której czytają głowice, wynosi od 14,8 do 15,5 ramki. Przy równym czytaniu ze wszystkich ramek byłoby to 15,3. Nie mówi to, jak głowice działają przy mowie.

**Wyuczone i nadal niezrozumiałe:** co znaczy którakolwiek ze 192 kolumn, czego szuka dana głowica, na co reagują filtry i bloki mnożenia. Zapis w AIM pokazuje, jak liczby są używane, a nie dlaczego są właśnie takie. Nazwy w programie opisują obliczenie, nie znaczenie.

## Wynik

| Pytanie | Odpowiedź |
|---|---|
| Oryginał (A), wersja przygotowana (B) i zbudowana z AIM (C) | te same bity w czterech ustawieniach ONNX Runtime |
| Wyniki pośrednie A i B | te same po wszystkich 165 porównanych wynikach |
| Wielkości zależne tylko od liczby ramek | te same bity co w oryginale |
| Wynik C wstawiony do całego kodera | to samo wyjście kodera, 32 dźwięki, cztery ustawienia |
| `aim verify` | brak różnic, 48 wejść i 16 prób automatycznych |
| NaN lub nieskończoność | brak |
| Konwersja przy domyślnych limitach | 1,6 s, szczyt pamięci 138 MiB (mediana czasu i największa pamięć z 3 prób) |
| Budowanie | 0,34 s, 114 MiB (1 próba) |

Oryginał ma 205 działań, a program 165, z tego 161 zapisanych wprost i 4 sploty jako `graph`. Zniknęło głównie liczenie położeń i rozmiarów, które zależy tylko od liczby ramek.

Wśród 48 wejść jest 43 różnych, bo cisza, dwie stałe wartości, dwa bardzo ciche szumy i impuls w ostatniej próbce dają tę samą tabelę. Impulsu nie wymieniono w kryteriach.

**Liczba wątków zmienia ostatnie bity, także w oryginale.** Między jednym a czterema wątkami różni się 85% liczb wyniku, najwyżej o 0,0000054. Pierwszym źródłem jest działanie `Log` w ONNX Runtime. To nie cecha AIM: przy tej samej liczbie wątków oryginał i program zawsze się zgadzały. Porównując modele, trzeba więc pilnować liczby wątków.

## Czy próba wykryłaby błąd

Wszystkie siedem celowych błędów zostało wykrytych, także przez `aim verify`.

| Błąd | Wejścia z innym wynikiem |
|---|---:|
| jedna waga zmieniona o najmniejszy krok | 46 z 48 |
| głowice 0 i 1 zamienione tylko w pytaniach | 48 z 48 |
| filtr splotu przesunięty o ramkę | 48 z 48 |
| obejście `1 − x` zamiast `x` | 48 z 48 |
| tabela położeń przesunięta o jeden | 48 z 48 |
| numery ramek od końca przesunięte o jeden | 48 z 48 |
| stała kolanka o najmniejszy krok | 48 z 48 |

Zmiana jednej liczby na wyjściu warstwy o najmniejszy krok zmieniła wyjście kodera dla 31 z 32 dźwięków, więc porównanie w całym koderze też jest czułe.

Ze 100 losowych wag zmienionych osobno o najmniejszy krok **97 zmieniło wynik, a 3 nie**. Dwie należą do poprawek siły przy brzegach. Są małe, a program dodaje do nich 1 i w tym dodawaniu tak drobna zmiana znika. Trzecia, bliska zera waga z pierwszego bloku, zginęła już w sumie przy mnożeniu przez macierz. Do losowania skrypt wliczył też 768 zer dopisanych przy eksporcie modelu. Żadna z tych trzech wag nie jest takim zerem.

## Co zmieniono po poznaniu wyniku

Kryteria i wejścia zostały bez zmian. Trzy osobne przeglądy nie podważyły zgodności bitów, ale znalazły nieścisłości. Poprawiono komentarze i kilka nazw w programie. Skrypt sprawdza teraz dodatkowo, czy C to naprawdę zbudowany program i czy porównano każdy wynik pośredni. Potem całą próbę powtórzono, a skróty wyników wyszły te same.

## Czego brakowało w zwykłym `net`

Nic nie zatrzymało pracy, ale program byłby krótszy i czytelniejszy, gdyby `net` miał:

1. **Funkcje dla różnych szerokości.** `fn` ma stałe wymiary, dlatego ta sama funkcja z kolankiem jest zapisana cztery razy, a blok mnożenia trzy.
2. **`Slice`, `Split` i `Pad`.** Dziś wybór kolumn wymaga osobnej tablicy numerów. Najdłuższa ma 4186 pozycji i służy tylko do pominięcia pierwszych 45 i ostatniej.
3. **Splot jako zwykłe działanie.** Teraz jest osobnym plikiem, a fragmentu `graph` nie można wywołać w `fn`. Dlatego części bloku splotu są rozpisane w `net`.
4. **Pojedynczą liczbę bez dodatkowego działania.** Stałą można wpisać jako `vector_f32(values=[0.08])`, ale przybywa wtedy działanie i `aim verify` zgłasza inną budowę. Dlatego stałe zostały w pliku wag, a ich wartości podaje komentarz.
5. **Zmienną liczbę ramek.** Program działa tylko dla 46.

Punkty 1, 2, 3 i 5 ma już tryb [`net multi`](../../../docs/multi-net-25.md). Nie użyto go, bo jego kontrola obejmuje budowę programu, a nie wyniki obliczeń.

## Czego to nie dowodzi

- **Mowy.** Żadne wejście nie jest nagraniem, a jakości rozpoznawania nie mierzono.
- **Pozostałych 14 warstw.** Inne stosy mają inne rozmiary i skracają czas. Nie próbowano też złożyć kilku warstw naraz.
- **Każdego wejścia.** Trzy niewykryte zmiany pokazują granicę tej próby.
- **Innych komputerów i silników.** Użyto jednego procesora Intel Xeon i ONNX Runtime 1.29.0. A, B i C liczy ten sam ONNX Runtime, więc próba sprawdza przepisanie, a nie jego obliczenia.

## Jak powtórzyć

Potrzebne pliki i wersje są takie jak w [etapie dźwięku](../cechy/README.md#jak-powtórzyć). NOWY_KATALOG wskaż poza repozytorium, bo trafią do niego wagi. Całość trwa poniżej dwóch minut.

```bash
python research/tinyasr/warstwa/przygotuj_warstwe.py model.onnx NOWY_KATALOG
```

```bash
python research/tinyasr/warstwa/sprawdz_warstwe.py porownaj model.onnx NOWY_KATALOG wynik.json
```

```bash
python research/tinyasr/warstwa/co_widac.py NOWY_KATALOG co_widac.json
```

W drugim poleceniu kod wyjścia 0 oznacza spełnione warunki. Skróty tabel wejściowych policzono na jednym procesorze. Na innym mogą wyjść inne, wtedy ten jeden warunek nie przejdzie.

Wag nie ma w repozytorium, dlatego sam plik `.aim` się nie uruchomi. Skróty SHA-256 wag, plików i wyników są w `wyniki.json`.
