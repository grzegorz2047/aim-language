# Plan debuggera sieci

31 grudnia 2026. Po wynikach detektora, pierwszym prototypie z chmury i uwagach Codexa oraz Antigravity.

**Cel: od odpowiedzi modelu dojść do części, które ją spowodowały, i sprawdzić to zmianą.**

## Co już jest

Gałąź `claude/network-debugger`, folder `research/debugger/`: krokowanie po warstwach, zatrzymania, podgląd, zmiany, ślad odpowiedzi, widok wag, kod AIM i import znalezisk.

Według pomiaru w chmurze sam ślad nie wystarcza. W przykładzie „The capital of France is” z dziesięciu głowic o największym wkładzie wyłączenie potwierdziło jedną. Głowica 12/0 miała mały wkład, a jej wyłączenie szkodziło bardziej niż najwyżej ocenionej.

## Etapy

| Etap | Co powstanie | Po czym poznamy, że działa |
|---|---|---|
| **1. Mapa przyczyn** | Wyłączenie każdej z 270 głowic i 30 bloków MLP, potem wybranych par. Lista według skutku | Sama odnajduje 16/0, 18/6 i 18/7 na powtórzonych ciągach |
| **2. Porównanie A/B** | Dwa przebiegi obok siebie i skok do pierwszej różnicy. Zapis zmiany, który da się powtórzyć | Dwa takie same przebiegi dają zero różnic, a zmiana w warstwie N pierwszą różnicę w warstwie N |
| **3. Znaleziska i wrażliwość** | Prawdziwe wyniki detektora i mapa Codexa przy częściach modelu | „Nie zmierzono” zamiast pustego pola. Mapa Codexa tylko przy blokach, nie przy głowicach |
| **4. Reguła zamiast głowicy** | Krótki kod AIM wstawiony za głowicę i sprawdzony na setkach zdań | Podana strata względem oryginału, na zdaniach spoza strojenia |

Etap 4 prowadzi prosto do `decode` i `simplify`.

## Pierwsze zadanie

Zatwierdzone 31 grudnia, wykonuje je sesja w chmurze razem z etapem 1.

**Czy 18/8 jest zapasem dla głowic 17/3, 18/6 i 18/7?** Głowica 16/0 musi przy tym działać. Wszystkie cztery korzystają z tego, co ona zapisuje, więc po jej wyłączeniu test 18/8 mógłby wyjść ujemnie z niewłaściwego powodu.

Wcześniejsze badanie zostawiło tu lukę: gdy 16/0 działa, a trzy głowice są wyłączone, wraca 24% szkody. Ktoś jeszcze korzysta z 16/0.

1. **Główny test:** ile z tych 24% znika po dodatkowym wyłączeniu 18/8.
2. **Drugi test:** czy 18/8 niesie część kopiowania, która zostaje po wyłączeniu całego obwodu.
3. **Trzeci test:** czy 17/8 jest zapasem dla 16/0.
4. Porównanie z innymi głowicami tych samych warstw, na nowych ciągach, z progami zapisanymi przed pomiarem.

## Odłożone

Rozbudowany język warunków, pełny graf połączeń słów i automatyczne nazwy funkcji.

## Dokładność

Widok „dokładny” to program AIM liczony obok modelu, „szkic” to zawsze przybliżenie. Prototyp nie jest zgodny co do bitu z biblioteką wzorcową: różnica wyniku sięga 0,00008.
