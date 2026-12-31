# Głowice 18/8 i 17/8 · Kryteria zapisane przed pomiarem

Zapisane 31 grudnia 2026, **przed pierwszym pomiarem na nowych ciągach**. Po tym commicie nie zmieniamy progów, kodu pomiaru ani ciągów.

Obwód kopiujący opisuje folder `research/puzzle/` na gałęzi `claude/puzzle-plan`. Zapis 18/8 oznacza warstwę 18 i głowicę 8, licząc od zera. A = 16/0, B = 17/3, 18/6, 18/7, C = A i B razem.

Pomysł do obalenia: 18/8 to zapas dla B. Wziął się z samych wag. 18/8 zapisuje podobnie do 18/6 i 18/7 i czyta te same klucze.

## Co wiadomo przed zamrożeniem

- Na ciągach roboczych zmierzono tutaj tylko A, B i C, żeby sprawdzić narzędzie. Wyszło D(A) = 5,442, D(B) = 4,177 i D(C) = 5,527. Tyle samo zapisano na tamtej gałęzi, choć kod powstał osobno.
- E3 dla 17/8 wyszło wcześniej na ciągach roboczych około 1,2 nata. T3 to więc sprawdzenie powtórzenia.
- Zestawów z T1 i T2 nie mierzono tutaj na żadnych ciągach. W zapisanych wynikach tamtej gałęzi też ich nie znaleziono. 18/8 występuje tam tylko w losowych zestawach kontrolnych, na ciągach o ziarnie 2.

## Ciągi i kod

| Co | SHA-256 |
|---|---|
| Ciągi robocze, ziarno 1, 32 ciągi | `f2fa62964f3e35fa60ff6b9b607822248a77d314c94638c68801021d3a141a06` |
| Nowe ciągi, ziarno 31, 256 ciągów | `866b3e0d64a2136782f4494d194956a14de7bd7d86dc626a3cbb4485663bf392` |
| Kod pomiaru i oceny | `34e407f357fe4d8b2171ef4101f42e59026878d84764c2b90655b0c2f1ae8ea6` |

Ciąg to znak początku, 32 różne losowe słowa i te same 32 słowa jeszcze raz. Ziarna 31 nie użyto wcześniej w żadnym pliku `research/puzzle/`. Suma kodu obejmuje [glowica_18_8.py](glowica_18_8.py), `netdbg/batch.py` i `netdbg/model.py`. Program odmawia pomiaru, gdy nie zgadza się któraś z sum albo pliki modelu, gdy zasady nie mają wypchniętego commita albo gdy wynik już istnieje. Oceny też nie zrobi innym kodem.

Każde otwarcie nowych ciągów zapisuje się w `wynik-18-8-starty.json`. Przerwany pomiar wolno powtórzyć, ale tylko tym samym kodem. Przed końcem program nie pokazuje żadnych wyników.

## Jak liczymy

- **D(X):** wzrost średniego błędu przewidywania słów od 2. do 32. w powtórce po wyłączeniu zestawu X.
- **G:** błąd w pierwszej połowie minus błąd w powtórce, bez zmian w modelu.
- **Wyłączenie:** wynik głowicy zastępuje średnia dla tej samej pozycji z ciągów roboczych. Wyłączenie zerem podajemy obok. Nie wpływa na ocenę.
- **Przedział:** 95%, 10 000 losowań całych ciągów ze zwracaniem, ziarno 5. Licznik i mianownik pochodzą z tego samego losowania.

| Pytanie | Miara |
|---|---|
| **T1, główne.** Czy przy działającym 16/0 wyłączenie 18/8 pogłębia szkodę po wyłączeniu B? To warunek, by nazwać ją zapasem dla B. | E1 = D(B+18/8) − D(B), udział U1 = E1 / (D(C) − D(B)) |
| **T2.** Czy 18/8 niesie resztę po całym obwodzie? | E2 = D(C+18/8) − D(C), udział U2 = E2 / (G − D(C)) |
| **T3.** Czy 16/0 i 17/8 wyłączone razem szkodzą bardziej, niż wynosi suma ich szkód osobno? To warunek, by podejrzewać zapas dla 16/0. | E3 = D(16/0+17/8) − D(16/0) − D(17/8) |

## Progi

**T1 i T2**, sprawdzane w tej kolejności:

1. „Nierozstrzygnięte”, gdy dolny koniec przedziału mianownika jest poniżej 0,3 nata.
2. „Tak”, gdy dolny koniec przedziału udziału wynosi co najmniej 0,25, a E jest większe niż dla każdej z 14 pozostałych głowic warstw 17 i 18 spoza C, dołączonych tak samo.
3. „Nie”, gdy górny koniec przedziału udziału jest poniżej 0,10.
4. W pozostałych przypadkach „częściowo albo nierozstrzygnięte”, z liczbami.

**Słowo „zapas” dla 18/8** pada tylko wtedy, gdy T1 daje „tak”, a dolny koniec przedziału E1 − D(18/8) jest powyżej zera. Bez tego słowo „zapas” nie pada. Gdy T1 daje „tak”, a cały ten przedział jest poniżej zera albo go obejmuje, piszemy, że 18/8 ma znaczenie, ale zapasu nie wykazano.

**T3 „tak”**, gdy dolny koniec przedziału E3 wynosi co najmniej 0,5 nata, a E3 jest większe niż dla każdej z 15 pozostałych głowic warstw 16 i 17 spoza C, wstawionych w miejsce 17/8. Inaczej „niepotwierdzone”, z liczbami.

Porównanie z innymi głowicami dotyczy średnich, bez przedziałów.

## Doprecyzowania

Progi są takie, jak je zlecono. Przed zamrożeniem dodano tylko to, czego brakowało:

- kolejność sprawdzania warunków w T1 i T2,
- nazwę „niepotwierdzone” dla T3, bo zlecenie podawało tylko warunek „tak”,
- pytania T1 i T3 zapisane tak, by odpowiadały mierzonej wielkości. W zleceniu brzmiały: „czy 18/8 jest zapasem dla B” i „czy 17/8 jest zapasem dla 16/0”,
- drugą, opisową miarę w logitach, z powodu podanego niżej,
- wprost, że „15 pozostałych głowic” w T3 to głowice spoza C. Bez tego zastrzeżenia byłoby ich 16, razem z 17/3.

## Czego wynik nie powie

- Dotyczy tylko powtórzonych ciągów losowych słów. O zwykłym tekście nie mówi nic.
- W T2 głowica 16/0 jest wyłączona. Jeśli 18/8 czyta właśnie jej zapis, to nie ma wtedy czego czytać. Odpowiedź „nie” w T2 nie znaczy więc, że 18/8 jest zbędna przy działającym 16/0. To sprawdza T1.
- **Błąd w natach nie rośnie po równo.** Głowica, która zawsze dokłada tyle samo do właściwego słowa, szkodzi swoim brakiem bardziej, gdy model i tak już się myli. Dlatego E1 większe od D(18/8) i dodatnie E3 mogą wyjść także dla głowic, które wcale na siebie nie reagują. „Zapas” znaczy tu więc tylko: brak tej głowicy szkodzi bardziej, gdy B jest wyłączone.
- Żeby było widać, czy chodzi o samo to zjawisko, podajemy też opis w logitach: o ile spada logit właściwego słowa ponad średnią wszystkich słów. Tam niezależne głowice dodają się prawie wprost. Ta miara nie ma progu i nie zmienia oceny. Jeśli nadwyżka zniknie w logitach, napiszemy to obok werdyktu.
- Dodatnie E3 nie mówi, że 16/0 i 17/8 robią to samo.
- Średnie do wyłączania pochodzą z 32 ciągów i przedział nie obejmuje ich niepewności.

Tabela z uwagą 17/8 i 18/8 w powtórce to opis. Nie ma progu.
