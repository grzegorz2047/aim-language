# Puzzle · Zamrożone kryteria dla obwodu indukcji

Zapisane 31 grudnia 2026, **przed pierwszym pomiarem obwodu**. Progi pochodzą z [planu](PLAN.md). Tu ustalamy dokładnie, jak je liczymy. Po tym commicie kryteriów i końcowych tekstów nie zmieniamy.

Wcześniej sprawdzono wyłącznie narzędzia. Obliczenia w [smol.py](smol.py) na zdaniu z 20 tokenów dały te same najlepsze podpowiedzi co Transformers, z różnicą wyników najwyżej 0,00005. Trzy przebiegi na losowych liczbach dały identyczne bity.

## Zakres na SmolLM2-135M

- Klockami są głowice uwagi. Neuronów MLP w tej próbie nie wyłączamy, więc nie wykluczymy ich udziału.
- Obwód ma od 1 do 3 głowic w roli A i od 1 do 3 w roli B. Każda głowica A leży w warstwie przed co najmniej jedną głowicą B.
- Końcowe teksty otwieramy raz, po commicie z wybranymi głowicami i regułami.

## Teksty

Tworzy je [dane.py](dane.py). Każdy zaczyna się od znaku początku tekstu. „Słowo” to token.

| Zestaw | Zawartość | SHA-256 tokenów |
|---|---|---|
| Ciągi do wyboru, ziarno 1 | 32 ciągi: 32 różne słowa i ich powtórzenie | `f2fa62964f3e35fa60ff6b9b607822248a77d314c94638c68801021d3a141a06` |
| Ciągi końcowe, ziarno 2 | jak wyżej | `39d8d53d1a1fed00bf2807bc74c2d0a3c2debcfee347472511f7132a4579dadb` |
| WikiText-2 `validation` do wyboru | 32 fragmenty po 256 tokenów, 32 artykuły | `3a1e8e74d05fc6ac2d0b4a95d545a8bb49876c5c5cb90d3b6fac706a5d59a4df` |
| WikiText-2 `test` końcowy | 64 fragmenty po 256 tokenów, 61 artykułów | `232d05cd0631890fac3afa3825a10437a25827f3a66294a5cb22fc3d80546831` |

## Jak liczymy

- **Błąd w połowie ciągu:** średni błąd przewidywania słów od 2. do 32. w danej połowie. Pierwszego słowa powtórki nie da się przewidzieć, więc je pomijamy w obu połowach.
- **Zysk z powtórki, G:** błąd w pierwszej połowie minus błąd w drugiej.
- **Wyłączenie głowicy:** jej wynik zastępuje średnia dla tej samej pozycji, policzona na tekstach do wyboru tego samego rodzaju.
- **Szkoda, D:** wzrost błędu w drugiej połowie. Na zwykłym tekście: wzrost błędu przewidywania następnego słowa w miejscach, w których bieżące słowo wystąpiło już wcześniej w tym fragmencie.
- **Przecięcie połączenia, P:** od wszystkiego, co czytają głowice B, odejmujemy bezpośredni wkład głowic A i dodajemy ich średnią. Inne części modelu nadal dostają prawdziwy wynik A. Połączenia przez warstwy pośrednie nie są przecinane.
- **Przedział niepewności:** 10 000 losowań ze zwracaniem, ziarno 5, przedział 95%. Losujemy całe ciągi, a na zwykłym tekście całe artykuły. W ilorazach licznik i mianownik pochodzą z tego samego losowania.
- **Losowe zestawy:** tyle samo innych głowic z tych samych warstw, bez głowic badanego obwodu. 100 różnych zestawów, ziarno 3. Gdy istnieje ich mniej, sprawdzamy wszystkie.

## Progi

| Kryterium | Warunek na końcowych tekstach |
|---|---|
| **K0** | Dolny koniec przedziału G wynosi co najmniej 1 nat. |
| **K1** | Dolny koniec przedziału D(A+B) / G wynosi co najmniej 0,20. D(A+B) jest większe niż w co najmniej 99% losowych zestawów. |
| **K2** | Dolny koniec przedziału P / D(B) wynosi co najmniej 0,50. P jest większe niż w co najmniej 99% prób z losowym A. |
| **K3** | Górny koniec przedziału 1 − D(B) / D(A+B) oraz 1 − D(A) / D(A+B) wynosi najwyżej 0,25. Pierwszy iloraz to część naprawiona po przywróceniu samego A, drugi po przywróceniu samego B. |
| **K4, ciągi** | Dolny koniec przedziału wyjaśnionej części wynosi co najmniej 0,80. Reguły dają mniejszy błąd niż każda z trzech kontroli: dolny koniec przedziału różnicy jest powyżej zera. |
| **K4, zwykły tekst** | Tak samo, z progiem 0,50. Gdy D(A+B) jest mniejsze niż 0,01 nata, wynik to „nierozstrzygnięte”. |
| **K5** | Program AIM całego modelu z dołączonym opisem i bez niego daje te same bity wszystkich wyników na tekstach końcowych. |

**Wyjaśniona część** to (szkoda po wyłączeniu − szkoda z regułami) / szkoda po wyłączeniu. Reguła zastępuje wzór uwagi głowicy. Przenoszoną treść nadal liczą wagi.

**Kontrole dla K4:** wynik zerowy, średnia dla pozycji oraz cudzy wzór, czyli reguła A w głowicach B i reguła B w głowicach A.

SmolLM2 zalicza próbę, gdy spełni K0–K5. „Nierozstrzygnięte” w części K4 nie jest zaliczeniem.

## Reguły

- **A:** patrz na poprzednie słowo. Pierwsza pozycja patrzy na siebie.
- **B:** znajdź wcześniejsze wystąpienie bieżącego słowa i patrz na słowo tuż po nim.

Dla B dopuszczamy cztery warianty. Jeden wybieramy na tekstach do wyboru:

| Gdy wystąpień jest kilka | Gdy słowo jest nowe |
|---|---|
| patrz na ostatnie | patrz na początek tekstu |
| patrz na wszystkie po równo | użyj średniego wyniku dla pozycji |

## Wybór głowic

Tylko na tekstach do wyboru:

1. 15 kandydatów na A z największą uwagą na poprzednim słowie i 15 na B z największą uwagą na słowie po wcześniejszym wystąpieniu, liczoną w drugiej połowie ciągów. Głowica 13/1 zawsze trafia do B.
2. Wyłączenie każdego z najwyżej 30 kandydatów osobno.
3. Przecięcie połączenia dla najwyżej 20 par: 5 najważniejszych A i 4 najważniejsze B.
4. Rozbudowa najlepszej pary do najwyżej 6 głowic. Najwyżej 40 dodatkowych zestawów. Wygrywa zestaw spełniający najwięcej warunków K1–K3, a przy remisie ten z mniejszą liczbą głowic.
5. Wybór wariantu reguły B.

Zgodność wag i bezpośredni wpływ na odpowiedź to informacje pomocnicze. Nie decydują o wyborze.
