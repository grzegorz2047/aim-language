# Podpowiadanie powtórzeń obok modelu · Plan próby do #19

**Wersja 4, po dwóch niezależnych przeglądach i uwagach Codexa (#2356). Kod jest gotowy i sprawdzony na sztucznych danych. Jeszcze niezamrożona. Niczego nie zmierzono ani nie pobrano.**

## Pytanie

Jawna reguła AIM patrzy na dotychczasowy tekst: „ostatnio po tych słowach stało X, więc teraz pewnie też X”. Czy taka podpowiedź, dołożona obok SmolLM2-135M-Instruct bez zmiany jego wag, **poprawia przewidywanie w dokumentacji technicznej**? I czy daje coś, czego nie dają prostsze sztuczki?

Model sam umie kopiować, więc odpowiedź „nie” jest realna i też się liczy.

## Podział pracy

Antigravity bada #19 w chmurze (Track A, #2351). Nie robimy tego drugi raz.

| Etap | Kto | Co powstaje |
|---|---|---|
| 1. Próba robocza | Antigravity, chmura | surowe liczby przy każdym tokenie tekstów roboczych |
| 2. Dobór i zamrożenie | Claude, przegląd Codexa | tabela zaufania według tego planu, kod, progi i skróty |
| 3. Końcowy sprawdzian | Claude, laptop, tylko CPU | jeden przebieg na tekstach, których nikt wcześniej nie użył |

## Jak działa podpowiedź

1. Znajdź wcześniejsze miejsca, w których ostatnie tokeny były takie same jak teraz. Porównuj najwyżej 4 tokeny wstecz i weź miejsca z najdłuższą zgodnością.
2. Podpowiedzią są tokeny, które stały zaraz potem. Kilka miejsc dzieli głos po równo.
3. Podpowiedź mieszamy z modelem z siłą λ. Bez zgodności λ = 0.
4. λ odczytujemy ze zwykłej tabeli. Reguła jest więc w całości jawna.

`indukcja2.aim` zwraca wzór uwagi, a nie token. Kroki 1–2 trzeba dopisać w AIM i porównać z wersją w Pythonie.

## Z czym porównujemy

| Wariant | Po co |
|---|---|
| **M0:** sam model | punkt odniesienia |
| **M1:** model lekko dostrojony temperaturą i częstością tokenów | odróżnia podpowiedź od zwykłego dostrojenia |
| **K1:** M1 + ostatnio użyte tokeny | czy wystarczy „to słowo niedawno padło” |
| **K2:** M1 + podpowiedź z losowego wcześniejszego miejsca | czy liczy się właściwe miejsce |
| **P:** M1 + podpowiedź | badany pomysł |

## Dokładne definicje

- **M1** = (1 − μ) · softmax(logity / T) + μ · częstość. Częstość = (liczba + 1) / (suma + 49 152), policzona na osobnych tekstach roboczych. T z listy 0,8; 0,9; 1,0; 1,1; 1,2. μ z listy 0; 0,01; 0,02; 0,05; 0,1. T i μ wybieramy razem, raz, przed λ i na tych samych dokumentach co λ. Przy remisie T najbliższe 1, potem mniejsze T, potem mniejsze μ.
- **P** = (1 − λ) · M1 + λ · podpowiedź.
- **Tabela ma 40 pól:** długość zgodności (1, 2, 3, 4), bieżący token wśród 50 pospolitych z puzzli lub nie, oraz prawdopodobieństwo, które M1 daje najmocniejszej podpowiedzi, czyli tej z największą liczbą głosów (do 0,01; do 0,1; do 0,5; do 0,9; więcej). Przy remisie najmniejszy numer tokenu.
- **λ** od 0 do 0,95 co 0,01. Każde pole ma jedną λ, wspólną dla wszystkich dokumentów. Wybieramy tę, która najbardziej obniża łączny błąd: każde miejsce waży 1 / (liczba miejsc w dokumencie), a WikiText-2 i oasst1 ważą po połowie. Dokument bez danego pola nic do niego nie wnosi. Przy remisie bierzemy mniejszą λ. Pole z mniej niż 100 miejscami dostaje 0. Bez górnej granicy jeden błąd dawałby nieskończoną karę.
- **K1** podpowiada tokeny z ostatnich W miejsc według liczby wystąpień. W to 64, 256 albo 1024, wybrane na tekstach roboczych, przy remisie mniejsze. Działa także bez zgodności, z jedną dodatkową λ.
- **K2** działa w tych samych chwilach co P. Losuje tyle samo miejsc ze zwracaniem, z całego wcześniejszego tekstu poza miejscami P i znakiem początku. Losowanie numer i (od 0) wskazuje w tej puli pozycję równą reszcie z dzielenia SHA-256 napisu `23,dokument,t,i` przez wielkość puli. Kolejność dokumentów nic więc nie zmienia i każdy może odtworzyć te same miejsca. Przy końcowym sprawdzianie zapisujemy je także do pliku. Gdy nie ma z czego losować, K2 = M1.
- K1 i K2 dostają własne tabele z tymi samymi polami i zasadami co P. Długość zgodności biorą z reguły P, a prawdopodobieństwo od własnej najmocniejszej podpowiedzi.
- **Okno:** `<|endoftext|>` i pierwsze 1023 tokeny tekstu na wejściu, przewidujemy pierwsze 1024 tokeny tekstu. Znak początku nie bierze udziału w szukaniu zgodności i nie bywa podpowiedzią. Tekst, który sam zawiera ten znak, odrzucamy.
- **Numery miejsc:** znak początku ma numer 0, przewidujemy miejsca t = 1…1024. Bieżący token to t − 1, a każda podpowiedź pochodzi z miejsca o numerze mniejszym niż t. Bez wcześniejszego tekstu P = K1 = K2 = M1.

## Teksty

- **Robocze:** WikiText-2 i oasst1 z Track A. Częstości i λ liczymy na różnych dokumentach. Do doboru λ potrzeba co najmniej 50 tysięcy tokenów.
- **Końcowe: 100 plików dokumentacji Gita** (`*.adoc`, wersja 2.55.0.windows.5), która leży już na laptopie.
  - Bez informacji o wydaniach i bez plików wklejanych do innych. Zostaje 149 plików po co najmniej 5000 bajtów.
  - Bardzo podobne strony, na przykład `git-checkout`, `git-switch` i `git-restore`, są spisane z samych nazw w `koncowe.py`. Zostaje jedna z każdej rodziny.
  - Losowanie z ziarnem 31. Za krótki plik zastępuje następny z listy. Gdy po odrzuceniach zostanie 80–99 plików, bierzemy wszystkie. Poniżej 80 sprawdzian nie rusza.
  - Końce linii zamieniamy na LF, znaczników nie usuwamy.
  - Teksty są zarezerwowane na busie, a Antigravity potwierdziło, że ich nie użyje (#2352, #2354).
- **Słabość:** to jeden rodzaj tekstu, pełen powtórzeń, który sprzyja podpowiedzi. SmolLM2 mógł widzieć te pliki w treningu. Lista 50 pospolitych tokenów pochodzi z Wikipedii i może tu pasować gorzej.

## Co mierzymy

- **Błąd (NLL):** średnia w dokumencie, potem po dokumentach.
- **Zysk:** błąd innego wariantu minus błąd P. Dodatni oznacza, że P jest lepszy.
- **Przedział 95%:** różnice liczymy w każdym dokumencie, potem 10 000 razy losujemy całe dokumenty ze zwracaniem (ziarno 5) i bierzemy percentyle 2,5 i 97,5. Wszystkie cztery porównania używają tych samych losowań.
- **Bilans odpowiedzi względem M0:** ile najlepszych odpowiedzi P naprawiło, a ile zepsuło. Przy remisie wygrywa najmniejszy numer tokenu.
- Opisowo: jak często reguła coś podpowiada i jak często trafia bez pomocy modelu.

## Kiedy kończymy bez końcowych tekstów

Na WikiText-2 i na oasst1 osobno dobieramy tabelę i na tych samych tekstach liczymy średni zysk P nad M1. To wynik zawyżony. Kończymy tylko wtedy, gdy **oba** zyski są mniejsze niż **0,01 nata na token** (około 1% niższa perplexity). Wniosek brzmi wtedy: „tej reguły nie warto dalej sprawdzać na takich tekstach”.

## Decyzja po końcowym sprawdzianie

Czytamy od góry, obowiązuje pierwszy pasujący wiersz. „Zysk” to zysk P nad M1.

| Warunek | Wynik |
|---|---|
| Górny koniec zysku poniżej 0 | podpowiedź szkodzi |
| Górny koniec poniżej 0,01, dolny powyżej 0 | zysk jest, ale za mały |
| Górny koniec poniżej 0,01 | nie pomaga w istotnym stopniu |
| Dolny koniec poniżej 0,01 | nierozstrzygnięte |
| Dolny koniec zysku nad **samym modelem M0** najwyżej 0 | lepsza od dostrojonego wariantu, ale nie wykazano poprawy nad samym modelem |
| P nie wygrywa pewnie z K1 i K2 (któryś dolny koniec najwyżej 0) | pomaga, ale nie wykazano, że dzięki dopasowaniu miejsca |
| Pozostałe | **podpowiedź pomaga w dokumentacji technicznej** |

Przy dwóch ostatnich wynikach, gdy bilans odpowiedzi nie jest dodatni, dopisujemy: „poprawia prawdopodobieństwa, ale nie liczbę trafień”.

## Co musi przyjść z chmury

1. Tokeny z numerami dokumentów, podział tekstów, skróty SHA-256 modelu i tokenizera, długość okna i znak początku.
2. Dla każdego miejsca, w dwóch krokach:
   - najpierw prawdopodobieństwo właściwego tokenu przy każdym T, z czego kod wybiera T i μ,
   - potem, już dla wybranych T i μ: zwycięzca M0 i zwycięzca M1 z prawdopodobieństwami oraz prawdopodobieństwa w M1 wszystkich podpowiedzi P, K1 (dla każdego W) i K2. To wystarcza do policzenia zwycięzcy po dowolnym zmieszaniu.
3. Pisemne potwierdzenie, że nikt nie użył plików `*.adoc`.

Obecny zapis Track A (#2354) nie obejmuje K1, K2 ani wszystkich prawdopodobieństw przy innych temperaturach. Służy do tego `zapis.py`. Tabeli zaufania z Track A nie przejmujemy, bo ma inną regułę i inne pola. **Jeśli danych zabraknie, etap 2 nie rusza.** Tabeli nigdy nie dobieramy na tekstach końcowych.

## Czego ta próba nie pokaże

- Nie mówi nic o prozie i rozmowach. Drugi rodzaj końcowych tekstów wymaga pobrania i osobnej zgody.
- Nie dowodzi, że model może być mniejszy. Do tego trzeba trenować go razem z podpowiedzią.
- Nie obsługuje odmiany słów. „Krzysztof” i „Krzysztofem” to dla reguły różne tokeny.
- Tablica n-gramów i pytanie, czy podpowiedź może zastąpić głowice z puzzli, to osobne kroki na później.
- Na sztucznych ciągach powtórek reguła wygrywa z samej budowy, więc nie są tu dowodem.

## Koszt i sprawdzenie

- **Czas:** końcowy przebieg to około 100 tysięcy tokenów. Próba z losowymi wagami tej samej wielkości dała około 163 tokeny na sekundę, czyli około 11 minut, a z porównaniami pewnie do 20.
- **Pamięć:** jeden dokument naraz, wyniki w kawałkach po 128 miejsc, zapis po każdym dokumencie.
- **Tokenizer:** oficjalna biblioteka `tokenizers` 0.22.1 jest już na dysku (`E:/AIM/work/dev6/tokenizers314`). Teksty robocze podzielone lokalnie muszą dać te same tokeny co w chmurze.
- **Kontrola:** zapisujemy liczby przy każdym tokenie, więc Codex może policzyć decyzję bez uruchamiania modelu. Publikujemy tylko liczby, nazwy i skróty plików, bez ich treści.

## Co wymaga zgody

1. Dodatkowy przebieg roboczy w chmurze.
2. Końcowy sprawdzian na laptopie.
3. Drugi rodzaj końcowych tekstów, jeśli ma być.
