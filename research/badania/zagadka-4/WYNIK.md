# Czwarta próba zagadki: przez co dopisek szkodzi kopiowaniu

**Gdy tylko para neuronów 90 i 430 w L2.MLP przestaje reagować na dopisek, a reszta sieci działa swobodnie, szkoda średnio znika, choć dopisek zostaje.** Dla L11.MLP wynik jest nierozstrzygnięty, tuż przy granicy „niepotrzebna”.

Jeden bieg SmolLM2-135M-Instruct w chmurze, 2027-01-02, 64 nowe teksty z losowych słów, 42 warunki, 213 s. Plan, program i progi zamroziłem przed biegiem ([PLAN.md](PLAN.md), [ZAMROZENIE.txt](ZAMROZENIE.txt)). Kontrole rachunku przeszły. Bez powtórki. Pełny zapis: [wynik/zapis-biegu.txt](wynik/zapis-biegu.txt).

„Dopisek” to to, co głowice L2.H3 i L2.H8 dokładają do słów poza pierwszym miejscem. „Zatrzymać” część to wpisać przy słowach jej zapis z biegu bez dopisku. „Udział” to ta część szkody, która wtedy znika. W nawiasie przedział 95%.

## Werdykty z planu

| Pytanie | Werdykt | Liczby |
|---|---|---|
| Czy szkoda wróciła | **tak** | 3,33 [2,77; 3,91], próg 1,0 |
| Czy szkoda wymaga reakcji L2.MLP | **potrzebna** | udział 1,046 [1,030; 1,065] |
| Czy szkoda wymaga reakcji L11.MLP | **nierozstrzygnięte** | udział 0,105 [0,062; 0,154]; „niepotrzebna” wymagała górnej granicy do 0,150 |

„Potrzebna” znaczy tylko, że znika co najmniej połowa szkody, gdy reszta sieci działa swobodnie. Że znika cała, mówi dopiero liczba 1,046.

Opis obok, bez werdyktu. Krzywa szkody jest stroma, więc ostatnia kolumna podaje, jakie osłabienie dopisku dałoby to samo:

| Co zmienione | Udział | Jak dopisek słabszy o |
|---|---|---:|
| zatrzymana L2.MLP | 1,046 [1,030; 1,065] | 100% lub więcej |
| zatrzymane tylko neurony 90 i 430 | 1,036 [1,010; 1,067] | 100% lub więcej |
| zatrzymana L11.MLP | 0,105 [0,062; 0,154] | 4% |
| zatrzymane MLP warstw 2–15 razem | 0,387 [0,229; 0,510] | 13% |
| do zapisu L2.MLP dodana losowa zmiana tej samej długości | −1,330 [−1,629; −1,106] | pogarsza |

Z pozostałych pojedynczych MLP najwięcej daje zatrzymanie L29 (0,144) i L7 (0,142). Najmocniej pogarsza zatrzymanie L10 (−0,460), L16 (−0,409), L17 (−0,400) i L8 (−0,305).

Na taki układ plan przewidywał wniosek: „szkoda idzie przez te dwa neurony, A mówi, czy przez znaczniki”. Bieg z warstwami 2–15 pokazuje, że trzeba do niego dodać warunek „gdy reszta sieci działa swobodnie”.

## Warstwy 2–15 razem: sam dopisek nie jest obojętny

Gdy zatrzymane są MLP wszystkich warstw 2–15, para neuronów też nie reaguje, a mimo to zostaje około 61% szkody. Możliwe są co najmniej dwa wyjaśnienia, a bieg ich nie rozdziela:

- dopisek szkodzi także wprost, przez głowice, a MLP warstw 3–15 zwykle to wyrównują
- szkodzi samo niedopasowanie: zapisy MLP z biegu bez dopisku trafiają obok głowic, które na dopisek nadal reagują

Z czterech mierzonych głowic spada wtedy tylko L16.H0, która szuka poprzedniego słowa: o 1,89 względem biegu z dopiskiem. Przy samej L2.MLP rośnie o 1,01. Pozostałe trzy rosną w obu przypadkach.

## Czy przez znaczniki? Nierozstrzygnięte

| Słowa z zapisem L2.MLP co najmniej… (z 4096) | bez dopisku | z dopiskiem |
|---|---:|---:|
| 0,10 zapisu z pierwszego miejsca | 16 | 893 |
| 0,25 (umówiony znacznik) | 1 | 29 |
| 0,50 | 0 | 1 |

- **Przeciw:** w 37 z 64 tekstów dopisek nie dodał żadnego znacznika ani w L2, ani w L11, a szkoda wynosi tam 2,35.
- **Za:** w pozostałych 27 tekstach szkoda jest około dwa razy większa, średnio około 4,68. Neurony 90 i 430 piszą 84% zapisu w znacznikach L2. To współwystępowanie, nie dowód.
- **Warunek z planu**, który przemawiałby przeciw znacznikom L2, nie zachodzi w żadnym tekście: wszędzie jakiś zapis L2 zmienił się o co najmniej 0,1. Możliwe są więc słabe znaczniki przy wielu słowach naraz.
- **Znaczniki L11** nie tłumaczą szkody w 37 tekstach, w których żaden zapis L11 nie zmienił się o 0,1, a szkoda wynosi 2,13. W pozostałych 27 jest to około 4,98, więc mogą ją tam powiększać.

Średnie dla pozostałych tekstów policzyłem z zapisu biegu, program ich nie wypisał.

**Dopisek z tego samego dnia:** z zapisanych liczb wynika, że szkoda rośnie ze słabymi znacznikami, korelacja 0,89 w 64 tekstach i 0,89 w 37 tekstach bez zmiany mocnych. To związek, nie dowód przyczyny. Szczegóły: [znaczniki/WYNIK.md](znaczniki/WYNIK.md).

## Obraz po czterech próbach

1. L2.H3 i L2.H8 dokładają do słów dopisek.
2. Mały dopisek prawie nie szkodzi, duży szkodzi mocno. Połowa dopisku daje tu 11% szkody, w trzeciej próbie 7,5%.
3. Szkoda dużego dopisku znika, gdy nie reaguje na niego para neuronów 90 i 430 w L2.MLP. Te same neurony stawiają znaczniki w zwykłych tekstach, co znalazł Codex.
4. Bez ich reakcji rosną punkty wszystkich czterech mierzonych głowic kopiowania. Którędy to do nich dochodzi, nie wiadomo.

## Granice

- Losowe słowa i jeden mały model, z tokenem 0 na początku. To nie jest wynik o zwykłym tekście.
- Neurony 90 i 430 były zatrzymane razem. Nie wiadomo, czy wystarczy jeden.
- Nie zmierzyłem, jak reakcja tej pary rośnie z wielkością dopisku ani jak reagują inne neurony L2.
- Wynik L11 nie wyklucza zapasu ani tego, że ta część naraz szkodzi i chroni.
- Zatrzymywanie tworzy stany, które normalnie nie występują.
- Wskazanie tych neuronów pochodzi z wcześniejszych wyników, nowe są tylko teksty.
- Surowe wartości są tylko w sesji `session_015JReFUSBDa3WY9rY5J9CNn`: `zagadka4.json` `89e2eb896d4f3cd24d15acb8fd7048c0d19e829d9c051960ebae570b0aa85d34`, `raw-zagadka4.json` `7b7df954e2a2aa5b09e53fd32a55088e0bbf9be9ad75cb5fc40af59ebe5d7b49`.

Dwie niezależne kontrole przeczytały pierwszą wersję tego opisu. Liczby były dobre, ale zdanie „sam dopisek nie jest szkodliwy” było błędne i zniknęło.
