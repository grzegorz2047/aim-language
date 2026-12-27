# Propozycja AIM 6.0 • Odczyt i decyzje według własnych reguł

[Wydana wersja 5.0](aim-5.0.md) · [Drugi krok, AIM 7.0](plan-7.0.md) · [Jak zacząć](cli.md)

**Cel dla programisty** — w jednym pliku `.aim` naucz model czytać numer zlecenia z formularza. Zdefiniuj, co oznacza poprawny numer i kiedy lepiej poprosić człowieka o odczyt. W innym programie użyj tego samego mechanizmu do pakowania zamówień. Żadne z tych zadań nie wymagałoby nowej instrukcji w kompilatorze.

Plan łączy propozycję Antigravity dotyczącą własnych rekordów i sprawdzania kosztów z propozycją Claude’a dotyczącą rozpoznawania cyfr i jawnej odmowy. Powodem wyboru dwóch przykładów jest [wynik planisty z 5.0](kontrola-nauki.md). Gdy reguła wystarcza do szybkiego rozwiązania, dokładamy pomiar, czy użycie sieci w ogóle coś poprawia. Odczyt z obrazów wymaga rozpoznawania wzorców, a małą skrzynię można sprawdzić w całości.

## Wypróbuj dziś na AIM 5.0

### Odczyt sześciu cyfr

Po [instalacji](cli.md) wykonaj w katalogu repozytorium polecenia poniżej. Przykład działa na lokalnych wzorach cyfr.

```sh
python examples/roadmap/propose.py demo
python -m unittest tests.test_roadmap_propose -v
```

W numerze `202622` dodatkowy piksel zmienia najlepszy odczyt na `292622`. [Prototyp Claude’a](proba-numeru.md) odnajduje poprawny wariant wśród ośmiu propozycji. Sprawdź również przypadki bez poprawnej sumy, z niewystarczającą pewnością i z pustym polem. [Eksperymentalny ONNX](../examples/roadmap/number.onnx) zawiera klasyfikator, wybór i regułę. Zbudowaliśmy go bezpośrednio, aby sprawdzić wykonalność przed dodaniem nowej składni do języka.

### Pakowanie skrzyni

Do skrzyni mieszczącej 4 kg i 3 litry możemy włożyć przedmioty o wartościach 7, 4 i 4. Pierwszy sam zajmuje całą skrzynię. Dwa pozostałe mieszczą się razem i mają większą wartość. Uruchom kolejno cztery próby i testy.

```sh
python examples/roadmap/crate.py --masks 1
python examples/roadmap/crate.py --masks 7 8
python examples/roadmap/crate.py
python examples/roadmap/crate.py --kg 4 --litres 3 --item 3 3 9 --item 1 1 5
python -m unittest tests.test_roadmap_crate -v
```

| Próba | Oczekiwany wynik | Powód |
|---|---|---|
| Tylko maska 1 | `FEASIBLE`, 7 punktów | Pierwszy przedmiot mieści się w skrzyni. Innych wariantów nie sprawdziliśmy. |
| Maski 7 i 8 | `UNKNOWN` | Wszystkie trzy naraz przekraczają limit. Czwarta pozycja nie istnieje. |
| Wszystkie 8 masek | `OPTIMAL`, maska 6, 8 punktów | Drugi i trzeci przedmiot zajmują 4 kg i 3 litry. Wszystkie pozostałe wyniki są gorsze. |
| Własny zestaw | `OPTIMAL`, maska 1, 9 punktów | Wspólna objętość dwóch rzeczy przekracza 3 litry. |

Podawaj `--item KG LITRY PUNKTY` do ośmiu razy, każda liczba od 1 do 255. Limity dopuszczają także zero. Kolejne bity maski, od najmłodszego, oznaczają kolejne przedmioty. Przy remisie zwycięża mniejsza maska. Pusta skrzynia jest dopuszczalna.

[Program AIM](../examples/roadmap/crate.aim) odrzuca błędne wybory, liczy obie sumy i wartość od zera. [Skrypt](../examples/roadmap/crate.py) sprawdza poprawność danych wejściowych, przygotowuje maski, uruchamia ONNX i SafeTensors, porównuje wynik i pilnuje, czy przegląd był kompletny. [Testy](../tests/test_roadmap_crate.py) niezależnie wyliczają koszty każdej maski, obejmują sumy do 2040 i powtarzanie najlepszej propozycji bez dowodu optymalności. Ten prototyp działa bez treningu. W 6.0 wybór i dowód mają trafić do grafu.

## Jak mógłby wyglądać program

Poniżej szkic interfejsu do dyskusji. AIM 5.0 nie kompiluje tej składni. Obraz obejmuje sześć pól po 64 bajty, w tym ostatnie pole z cyfrą kontrolną. Sieć `digit` dostarcza oceny dziesięciu klas. Funkcje `luhn` i `quality` należą do programu użytkownika.

```text
record Form { cells: [[u8; 64]; 6] }

immutable fn valid(d: [u8; 6]) -> bool {
    return luhn(d) % 10 == 0
}

for i in 0..6 {
    choices[i] = top(digit(form.cells[i]), 8)
}
propose digits from choices limit 8
    check valid(digits)
    accept quality(digits, choices) >= threshold
    else abstain
```

1. `top` porządkuje klasy według oceny, a przy remisie według mniejszego indeksu. Łączna ocena to suma ocen wybranych klas w stałej kolejności. Wersja podstawowa używa skwantowanych ocen całkowitych z jawną skalą. Pełny remis propozycji rozstrzyga niższa suma rang, potem porządek leksykograficzny rang.
2. Dla niezależnych pól chcemy znaleźć osiem najlepszych numerów. Licząc rangi od zera, wystarczy sprawdzić układy, w których iloczyn sześciu wartości `ranga + 1` nie przekracza ośmiu. Każdy pominięty układ miałby przed sobą co najmniej osiem kombinacji o nie gorszej ocenie i niższej sumie rang. Test porówna wybór z pełnym przeglądem miliona możliwości. Reguła filtruje dopiero końcowe propozycje, więc poprawna dziewiąta może zostać pominięta.
3. `check` jest czystą, niezmienną funkcją. Nie wywoła modelu, nawet pośrednio, nie zmieni stanu i nie odczyta plików. W pakowaniu sama obliczy masę, objętość i punkty na podstawie wejścia oraz maski. Ocenom sieci wolno ustalać kolejność, nigdy zastępować tych obliczeń.
4. Funkcja `quality` ocenia niepewność. W pilotażu dzieli masę najlepszego zgodnego numeru przez sumę mas zgodnych numerów w puli powiększoną o jedną dziesiątą masy poza pulą. To przybliżenie dla konkretnej sumy kontrolnej. W prototypie masa najlepszego zgodnego numeru poniżej 10⁻⁷ powoduje odmowę również w wariancie bez progu oceny. Zapobiega to zmianie decyzji przez zaokrąglenia w obliczeniu reszty. Przy innej regule trzeba dobrać i przetestować własną ocenę. W 6.0 raport ma również podawać liczbę propozycji i przewagę nad kolejnym pasującym numerem, jeśli taki istnieje. Brak wyniku lub zbyt słaba ocena dają `ABSTAIN`. Puste pole lub bajt większy niż 16 dają błąd danych.

**Co wolno wywnioskować** — `MATCH` oznacza zgodność numeru z regułą i progami. Dwa różne numery mogą przejść kontrolę. W zadaniach optymalizacji `FEASIBLE` oznacza spełnienie ograniczeń, `OPTIMAL` dodatkowo wymaga dowodu. `INFEASIBLE` wymaga dowodu braku rozwiązań. Wyczerpanie budżetu bez rozwiązania daje `UNKNOWN`. Błędne wejście ma osobny kod błędu. Dotychczasowy `plan` i tryb `fast` z 5.0 zachowują swój kontrakt.

## Kolejność prac i warunki przejścia

Każdy wiersz kończymy przykładem do skopiowania, instrukcją interpretacji wyniku i testami na Windows i Linuksie. Numery poniżej są proponowane. Nie stanowią listy wydanych funkcji.

| Etap | Co zrobi użytkownik i co opiszemy | Test przed przejściem dalej |
|---|---|---|
| 5.0.1 | Bezpiecznie wznowi zadanie po awarii. Wyjaśnimy pełne nazwy opcji, CSV, ostrzeżenia treningu, `profile` po instalacji oraz uruchamianie na Windows. | Dwa procesy dają identyczny plik SafeTensors przy tych samych wersjach narzędzi. Opróżnienie bufora wyjścia poprzedza zapis postępu. Przerwany zapis, stare modele, ścieżki ze spacjami i `verify --rows` bez cichego ignorowania danych. |
| 5.1 | Zadeklaruje `record` z nazwanymi polami, `u16le` i tablicami, wczyta 384 bajty cyfr. | Przeliczenie rozmiaru i kosztu przed alokacją, granice pól, zamiana kolejności bajtów, stare ramki. |
| 5.2 | Napisze funkcję i pętlę o stałej liczbie kroków. Obliczy sumę kontrolną z szerszym `*`, `/` i `%`. | Porównanie z ręcznie rozwiniętym kodem, dzielenie przez zero, przepełnienie, odrzucenie rekurencji i nadmiernego rozmiaru grafu. |
| 5.3 | Obejrzy trzy klasy i oceny każdego pola przez `top`. | Identyczna kolejność na remisach i granicach kwantyzacji w obu formatach, odrzucenie błędnego K i ocen NaN oraz nieskończoności. |
| 5.4 | Doda własną niezmienną regułę oraz funkcję kosztu. Odczyta powód odrzucenia. | Zmieniony koszt, obcy bit, brak pozycji, zależność od sieci i zmiana reguły przy aktualizacji wag nigdy nie przechodzą kontroli. |
| 5.5 | Złoży `propose … check … else` z limitem 1–8 i jawną odmową. | Wszystkie remisy, duplikaty, pusty wynik, przypadek z dobrym kandydatem poza limitem oraz porównanie z pełnym przeglądem. |
| 5.6 | Wybierze najlepszą dopuszczalną maskę lub doda ograniczony, dokładny przegląd do 256 masek. | Wszystkie maski dla 0–8 przedmiotów. Sama propozycja nigdy nie daje dowodu. Osobny przypadek bez rozwiązania z wymaganą minimalną wartością. |
| 5.7 | Połączy rozpoznawanie, kontrolę i wynik w jednym modelu. Wyeksportuje także wersję z otwartymi wagami. | Sam ONNX bez źródeł i bez Pythona w grafie, SafeTensors z ogólnym wykonawcą, te same decyzje przy różnych partiach i kolejnościach wierszy. |
| 5.8 | Wymieni sieć i zobaczy w audycie zmienione wagi, grupy danych i regresje. | Rozłączne grupy, próba walidacji na jednym rekordzie, 20 losowych inicjalizacji, porównanie z heurystyką, kontrola limitu regresji i integralności `check`. |
| 5.9 | Uruchomi formularz i skrzynię. Odczyta raport jakości, pamięci i czasu p50/p95. | Niezależny zbiór testowy, zamrożone progi, pomyłki i odmowy liczone osobno. Porównanie ze zwykłym kodem i dobrze zoptymalizowanym C przy tej samej pracy. |
| 6.0 | Przeniesie oba programy na drugi komputer według poradnika migracji. | Instalacja w czystym środowisku, zgodność modeli 5.0 i nowych przykładów, odtworzenie raportu, testy dokumentacji oraz niezależna recenzja. |

W CLI zachowujemy `row` od zera i numer fizycznej linii `line` od jedynki. Nowe tryby muszą zwracać jednoznaczne błędy JSON i nie gubić informacji o ostatnim poprawnym wierszu. Przy wznowieniu ze zwykłym strumieniem wyjściowym trzeba przewidzieć duplikat po przerwaniu między zapisem odpowiedzi a zatwierdzeniem postępu.

## Kiedy dodatkowe propozycje mają sens

W [rozszerzonej próbie Claude’a](proba-numeru.md) wykorzystaliśmy 1797 obrazów cyfr z [AIM Lab 02](laboratorium-2.md). W każdym z 20 podziałów osobne obrazy służyły do ustawienia progu i do pomiaru na 6000 syntetycznych formularzy. Próg dla ośmiu propozycji dobieraliśmy do odsetka błędnych odczytów prostszej metody na części przeznaczonej do strojenia. Tabela pokazuje mediany odsetków **wszystkich** formularzy z części pomiarowej. Pozostałe przypadki w każdej próbie to odmowy.

| Metoda z kontrolą sumy | Poprawny odczyt | Błędny odczyt |
|---|---:|---:|
| Najlepszy odczyt | 72,175% | 0,367% |
| Do ośmiu propozycji, trzy klasy na pole, próg | 79,992% | 0,350% |
| Do ośmiu propozycji, pełny ranking, próg | 81,275% | 0,408% |

W wariancie bez progu oceny pierwsza pasująca z ośmiu propozycji dała aż 3,883% błędnych odczytów w medianie. Z kolei przyznanie nieskończonej przewagi jedynej pasującej propozycji i dobieranie progu wyłącznie na podstawie tej przewagi skończyło się odrzuceniem wszystkiego. Dlatego w szkicu próg dotyczy oceny uwzględniającej również masę pominiętych numerów. Gotowy graf ma jeden próg demonstracyjny i korzysta z pełnego rankingu. W 5.9 zmierzymy też tańsze warianty z czterema propozycjami albo trzema klasami na pole.

**Proponowane kryterium korzyści** — uzyskać co najmniej 5 punktów procentowych więcej poprawnych odczytów przy tym samym lub mniejszym odsetku błędnych odczytów względem najlepszej klasy z kontrolą. Wynik trzech klas jest obiecujący. Podziały ponownie wykorzystują te same obrazy, a limit błędu na danych do strojenia nie gwarantuje wyniku po przeniesieniu. Konieczna jest niezależna próba na nowych danych z zamrożonymi progami. Wydzielimy grupy przed tworzeniem numerów i opublikujemy wyniki dla nieczytelnych oraz uszkodzonych danych. Jeśli przewaga zniknie, prostsza metoda pozostanie domyślna. Żadna zaakceptowana odpowiedź nie może łamać sumy kontrolnej nawet po podmianie wag na losowe. W próbie Claude’a jedna z losowych sieci zaakceptowała 12,7% formularzy i każdy z tych odczytów był błędny mimo poprawnej sumy. Dlatego wymiana sieci wymaga też ponownego pomiaru jakości przed dopuszczeniem jej do pracy.

Po przejściu tych prób wynik zlecenia będzie można przekazać do [generatora potwierdzeń AIM 7.0](plan-7.0.md).
