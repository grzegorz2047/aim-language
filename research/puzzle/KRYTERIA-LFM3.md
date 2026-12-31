# Puzzle · Zamrożone kryteria dla LFM3-1.7B

Zapisane 31 grudnia 2026, **przed pierwszym pomiarem obwodu w LFM3**. Definicje, których tu nie zmieniamy, są w [pierwszych](KRYTERIA.md) i [drugich](KRYTERIA-2.md) kryteriach.

LFM3 badamy jako wyjątek od [planu](PLAN.md). SmolLM2 nie spełnił K3 o 0,02 punktu procentowego, a decyzja o przejściu dalej zapadła mimo to.

## Pytanie

Czy w modelu o innej budowie jest ten sam obwód „co było przede mną” → „co było potem” i czy opisuje go **ta sama reguła, bez dopasowywania**?

## Narzędzie

[lfm.py](lfm.py) liczy LFM3 w NumPy na oryginalnych wagach, SHA-256 `135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330`. Na zdaniu z 21 tokenów dało te same najlepsze podpowiedzi co Transformers, z różnicą wyników najwyżej 0,00005. Dwa przebiegi na losowych liczbach dały te same bity.

## Klocki w LFM3

- **Głowica uwagi**, jak w SmolLM2. Zapis `4/3` to warstwa 4, głowica 3.
- **Splot na jedną odległość.** Warstwa splotowa bierze informację z bieżącego słowa i 6 poprzednich. Każdą z 7 odległości traktujemy jak osobny klocek. Zapis `3/s1` to splot w warstwie 3, słowo o jedno miejsce wcześniej.

To zmiana wobec planu, który mówił o pojedynczym kanale splotu. Jeden z 2048 kanałów to jedna liczba na słowo, za mało, żeby zapamiętać, jakie to było słowo. Odległość odpowiada temu, czym w głowicy jest wybór miejsca.

LFM3 normuje wynik każdej warstwy. Wkład klocka liczymy po tej normie, ze skalą całej warstwy. Wyłączenie zastępuje go średnim wkładem dla tej samej pozycji i nie zmienia skali pozostałych klocków.

## Reguły, takie same jak w drugiej rundzie

- **A w głowicy:** patrz na poprzednie słowo. **A w splocie:** klocek `s1` robi to z samej budowy, więc ta część opisu jest prawdziwa bez sprawdzania.
- **B:** [reguła z drugiej rundy](KRYTERIA-2.md) bez żadnych zmian. Lista 50 pospolitych tokenów powstała tak samo, na słowniku LFM3: [pospolite-lfm3.json](wyniki/pospolite-lfm3.json), SHA-256 `f22f781e97b0dd17c576e4943d51bc63430321a1c0fdb47af25e9f3c16b762e2`.
- **Cudzy wzór w kontrolach:** B patrzy na poprzednie słowo. A w głowicy dostaje regułę B, a A w splocie bierze słowo sprzed dwóch miejsc.

## Teksty

| Zestaw | Zawartość | SHA-256 tokenów |
|---|---|---|
| Ciągi robocze, ziarno 11 | 32 ciągi | `a674bcb441096302927aa864dd8df895aea34141132da9cc39d6e58266adf0df` |
| Tekst roboczy | 32 fragmenty z pierwszych 300 artykułów `train` | `d19c5d1684d3f569cadd3472cf786fee88182e3803013cf0111bf82a8578344d` |
| Ciągi końcowe, ziarno 12 | 64 ciągi | `dcd524f488a5da6a98cd5e2c4db709dcf23fc8664279d36ddc2ee9ca327daf0c` |
| Tekst końcowy | 64 fragmenty, artykuły `train` od 451., dotąd nieużywane | `c55b165c6e30382c1fa98786159f4f215300081eb4bdcfd04895a3dad258213d` |

Losowe zestawy klocków liczymy na pierwszych 16 ciągach końcowych. Zestaw losowy zawiera inne klocki z tych samych warstw: inne głowice albo inne odległości splotu.

## Wybór klocków

Tylko na ciągach roboczych:

1. Na B: 12 głowic z największą uwagą na słowie po wcześniejszym wystąpieniu. Każdą wyłączamy osobno. Zostają 4 najważniejsze.
2. Na A: klocek `s1` każdej warstwy splotowej i 8 głowic z największą uwagą na poprzednim słowie. Dla każdego przecinamy połączenie z tymi 4 głowicami B.
3. Rozbudowa najlepszej pary do najwyżej 3 klocków w roli. Najwyżej 40 zestawów. Wygrywa zestaw spełniający najwięcej warunków K1–K3, a przy remisie mniejszy, potem ten z większym K1.

Reguł nie wybieramy ani nie poprawiamy.

## Progi

Takie same jak w drugiej rundzie: K0, K1, K2, K3, K4a, K4b, K4c, K4d i K4e. Zmienia się tylko K5:

- **K5:** program AIM z warstwami od pierwszego do ostatniego klocka obwodu daje te same bity z opisem i bez niego na wszystkich 128 tekstach końcowych.

Obwód uznajemy za **ten sam**, gdy spełnione są wszystkie warunki. Jeśli przejdą K0–K2, a zawiedzie K3 lub K4, napiszemy dokładnie, co się powtórzyło, a co nie.

## Dopisane po wyborze klocków, przed otwarciem tekstów końcowych

Wybór na ciągach roboczych: **A = 13/s1** (splot, jedno słowo wcześniej), **B = 14/5 i 22/14** (głowice). Liczby są w [kandydatach](wyniki/lfm3-kandydaci.json) i [zestawach](wyniki/lfm3-wybor.json).

Wśród 19 kandydatów na A splot 13/s1 dał przy przecięciu 3,83 nata szkody, a następny 0,05. Policzyliśmy 9 zestawów do 3 klocków. Trzy z nich spełniły wszystkie trzy warunki, wygrał ten z największym K1. Większych nie liczyliśmy, bo przy remisie wygrywa mniejszy.

Reguł nie sprawdzaliśmy na tekstach roboczych. Wynik końcowy będzie ich pierwszym pomiarem w LFM3.
