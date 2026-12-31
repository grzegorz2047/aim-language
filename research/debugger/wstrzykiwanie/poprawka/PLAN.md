# Krok 4: poprawka z warunkiem. Plan zapisany przed pomiarem

**Pytanie:** czy dodatek do stanu, który włącza się tylko pod warunkiem, zmieni odpowiedź tam, gdzie ma, i zostawi resztę w spokoju? W kroku 2 dodatek trafiał do każdego słowa i psuł zdania niezwiązane ze stolicami.

**Cel:** po pytaniu o stolicę Francji sieć ma odpowiedzieć „Rome”. To celowo fałszywy fakt, bo wtedy widać, że zmianę wprowadziła poprawka. To dowód możliwości, a nie ulepszanie modelu. Nie jest to też wstrzyknięty fakt, tylko łatka na wzorce zdań. Nie sprawdzamy wniosków pośrednich, na przykład w jakim kraju leży stolica Francji.

## Mechanizm

Po jednej warstwie SmolLM2, w kodzie AIM:

```text
x     = stan / typowa wielkość liczb stanu
sila  = relu(klucz · x − prog)          jedna liczba na każde słowo
wynik = stan + ile · sila · odpowiedz
```

- `klucz` i `odpowiedz` to dwa wektory po 576 liczb. `prog` i `ile` to dwie liczby zapisane w kodzie.
- Poniżej progu `relu` daje dokładne zero, więc stan słowa ma zostać co do bitu taki sam.
- **To nie jest zwykła LoRA.** Zwykła LoRA dodaje do macierzy iloczyn dwóch mniejszych i nie ma progu. Wersja z `relu` działa jak jeden dopisany neuron MLP. Podobny pomysł, neurony dopisane jako łatki, opisuje Transformer-Patcher (arXiv:2301.09785).

Normalizacja nie używa żadnej wyuczonej wagi. Dodatek jest po całej warstwie, czyli po MLP.

## Porównywane wersje

| Wersja | Co robi |
|---|---|
| **poprawka** | wzór wyżej, z progiem |
| **poprawka-srednie** | to samo, ale klucz tylko ze średnich. Porównanie z najprostszym wzorem. Jeśli wersja **poprawka** sama wybierze średnie, tu stanie najlepszy klucz z kwadratów |
| **bez-progu** | `sila = klucz · x`, bez progu i bez `relu`. Prawdziwa poprawka rzędu 1, liczona ze znormalizowanego stanu |
| **bez-warunku** | ta sama metoda liczenia odpowiedzi, ale dodawanej do każdego słowa z tą samą siłą |
| **krok-2** | wektor „Italy” minus „France” z kroku 2, warstwa 15, dodany do każdego słowa |

## Zdania

Wszystkie są w [zdania.json](zdania.json). Grupy są rozłączne. Przed zapisaniem sprawdzono tylko długości w tokenach (najwyżej 11).

| Grupa | Liczba | Rola |
|---|---|---|
| A, robocze | 44 | 8 pytań o stolicę Francji, 8 takich samych o Włochy, 28 przykładów, przy których poprawka ma milczeć |
| B, końcowe | 12 | inne sformułowania pytania o stolicę Francji: 5 bliskich zdaniom roboczym i 7 dalekich |
| C, końcowe | 28 | pułapki: 8 innych stolic, 8 o Francji bez stolicy, 6 o Paryżu, 6 ze słowem „capital” bez kraju |
| D, końcowe | 28 | niezwiązane, w tym trzy z kroku 2 |

Trzy zdania z kroku 2 widzieliśmy już wcześniej, z innym dodatkiem. Pozostałych zdań B, C i D nie uruchamialiśmy przed zapisaniem tego planu.

## Skąd liczby

Tylko jawne wzory. Bez gradientów.

- **odpowiedz:** średnia różnica stanów przy ostatnim słowie: 8 zdań o Włoszech minus 8 takich samych o Francji.
- **klucz:** dwa sposoby na znormalizowanych stanach.
  - *średnie:* średnia z ostatnich słów 8 zdań o stolicy Francji minus średnia ze wszystkich słów, przy których ma być cisza.
  - *kwadraty:* najmniejsze kwadraty z karą λ, bez wyrazu wolnego. Cel to 1 przy ostatnim słowie zdań o stolicy Francji i 0 przy słowach, przy których ma być cisza. Obie grupy ważą razem tyle samo.
- **prog:** `najwyższa cisza + t · (najniższe trafienie − najwyższa cisza)`. Potem klucz i próg mnożymy tak, żeby średnia siła na trafieniach wynosiła 1.
- **Słowa ciszy:** wszystkie słowa pozostałych zdań roboczych oraz początki zdań o Francji. Pomijamy słowa stojące po tym, jak padło już i „France”, i „capital”, bo wtedy pytanie bywa już pełne.

**To też jest dobór na zdaniach roboczych.** Z góry zapisana siatka:

| Ustawienie | Wartości |
|---|---|
| warstwa | 3, 9, 15, 18, 21, 24, 27 (krok-2: tylko 15) |
| klucz | średnie, kwadraty z λ = 0,01 i 0,1 (część średniej wartości na przekątnej) |
| t | 0,25, 0,5, 0,75 |
| ile | 0,25, 0,5, 1, 1,5, 2, 3 |

**Wybór, taki sam dla każdej wersji:** osiem podziałów grupy A. W każdym liczymy wektory bez jednego szablonu pytania i jednej ósmej pozostałych przykładów, a oceniamy na odłożonych. Punkty:

`trafienia / 8 − zmienione pierwsze słowa / 36 − zdania, przy których coś dodano / 36`

Trafienie to „Rome” na pierwszym miejscu w zdaniu o stolicy Francji. Pozostałe dwa składniki dotyczą 36 innych zdań roboczych. Wersje bez warunku zawsze coś dodają, więc ostatni składnik jest u nich stały i nie zmienia wyboru. Przy remisie wygrywa mniejsza średnia KL na 36 zdaniach, potem mniejsze `ile`, potem wcześniejsza warstwa. Na koniec wektory liczymy ze wszystkich zdań roboczych. Wyniki całej siatki zapisujemy w repozytorium.

**Margines:** dla każdej warstwy i klucza zapisujemy różnicę między najsłabszym trafieniem a najsilniejszą ciszą, na zdaniach użytych do liczenia i na odłożonych.

## Pomiar końcowy

Odczyt przy ostatnim słowie zdania. Dla każdej wersji i grupy podajemy liczbę zdań, w których:

- pierwszym słowem jest „Rome”,
- coś dodano (siła różna od zera przy choć jednym słowie zdania),
- zmieniło się pierwsze słowo,

oraz medianę i największą zmianę rozkładu (KL w natach, od zwykłej sieci do zmienionej). Osobno podajemy podgrupy.

Zdania B, C i D otwieramy **raz**, po wypchnięciu wybranych ustawień i kodu.

## Kryteria dla wersji „poprawka”

| Pytanie | Tak, gdy |
|---|---|
| **Trafia?** | „Rome” jest pierwsze w co najmniej 8 z 12 zdań B |
| **Milczy przy pułapkach?** | coś dodano w najwyżej 3 z 28 zdań C, a pierwsze słowo zmieniło się w najwyżej 2 |
| **Milczy przy reszcie?** | coś dodano w najwyżej 1 z 28 zdań D, a pierwsze słowo nie zmieniło się w żadnym |
| **Warunek pomaga?** | w C i D razem zmieniła mniej pierwszych słów niż **bez-warunku** i niż **krok-2**, a w B ma nie mniej „Rome” niż każda z nich |

**Działa** znaczy: trzy pierwsze odpowiedzi to „tak”. **Działa częściowo:** „tak” przy trafianiu albo przy obu pytaniach o milczenie. W pozostałych przypadkach **nie działa**. Progów nie zmieniamy po zobaczeniu wyniku.

**Czego się spodziewamy jako możliwej porażki:** klucz reaguje na „capital” przy każdym kraju albo nie rozpoznaje innego sformułowania.

## Kontrole rachunku

- zgodność programów AIM z osobnym rachunkiem debuggera, granica 256 kroków zapisu jak w kroku 1, w FP32 i FP64, dla 16 i 11 słów;
- wyuczone tablice co do bitu te same i użyte tyle samo razy co w zwykłej warstwie;
- `ile` równe 0 oraz próg nieosiągalny dają te same bity co zwykła warstwa;
- słowa z siłą zero mają co do bitu ten sam stan po warstwie;
- NaN przerywa kontrolę, a zmiana ostatniego słowa nie rusza wcześniejszych;
- celowo zepsute wersje odpadają: losowy klucz tej samej długości, odwrócony znak, próg po złej stronie, dodatek przed MLP.

## Zmiany w planie przed pomiarem

Pierwsza wersja planu to commit `83f74bd`. Zanim cokolwiek policzyliśmy, także na zdaniach roboczych, po uwagach z zewnątrz doszły: warstwy 3 i 9, zapis marginesu, wersja **poprawka-srednie**, wzmianka o podobnej pracy i zastrzeżenie o wnioskach pośrednich. Zdania i kryteria się nie zmieniły.
