# Kryteria zapisane przed policzeniem wyników końcowych

Ten plik, listy słów i skrypty trafiły do repozytorium, zanim model zobaczył choć jedno słowo z zestawu końcowego. Miary i ustawienia dobrano wyłącznie na zestawie roboczym. Potem się ich nie zmienia. Poprawka błędu w skrypcie będzie opisana w raporcie razem z wynikiem sprzed poprawki.

## Co ustalił zestaw roboczy

- **Głosy.** Według reguły z [`KROK0.md`](KROK0.md) wszystkie trzy rozumieją całe zdania (`gosia` 1,3%, `darkman` 2,7%, `mc_speech` 0,7% błędnych słów). W pojedynczych słowach `darkman` ma 33% poprawnych przy wymaganych 60%, więc **odpada z głównego testu A**.
- **W teście B** głos zostaje, jeśli w co najmniej 60% roboczych zdań model zapisze jedno z dwóch badanych słów. Regułę ustalono przed próbą. `darkman` ma 48%, więc odpada.
- **Zostają dwa głosy, `gosia` i `mc_speech`.** Wszystko, co wyjdzie, dotyczy tej jednej pary głosów z jednego generatora. `darkman` wraca tylko w pomocniczym wariancie A, w którym słowo pada wewnątrz zdania.
- **Opóźnienie.** Model zapisuje kawałek słowa około 300 ms po tym, jak padnie. Stąd 240 ms ciszy wokół słowa i dodatkowe, przesunięte okna pomiaru.

## Zestaw końcowy

Plik [`slowa.json`](slowa.json), dział `końcowe`. Żadne słowo nie powtarza się w zestawie roboczym. Przykłady z polecenia są w końcowym.

- 81 par różniących się jedną głoską: po 27 z różnicą na początku, w środku i na końcu
- 71 par wyraźnie różnych, złożonych z tych samych słów: tyle samo głosek i na każdym miejscu inna
- 24 pary słów brzmiących tak samo, każda z 8 zdaniami: po dwa na każde słowo ze wskazówką przed słowem i po dwa ze wskazówką po słowie

Pary, których granice lub wymowa się nie udadzą, nie są usuwane.

## Jak powstaje dźwięk

Piper bez losowości, 16 kHz, jednakowa średnia głośność każdego kawałka. Słowo wypowiedziane osobno jest wklejone między te same kawałki zdania i 240 ms ciszy z każdej strony. Zaczyna się zawsze w próbce będącej wielokrotnością 160 ms. Granice pochodzą z dźwięku generatora: od pierwszego do ostatniego miejsca głośniejszego niż szczyt minus 40 dB. Model ich nie wyznacza.

## Test A

**Miara.** Od każdej ramki odejmuje się średnią tej warstwy z zestawu roboczego. Odległość dwóch ramek to 1 minus cosinus kąta. Dwa słowa dopasowuje się w czasie (DTW) i bierze średni koszt na ramkę. Z sześciu sprawdzonych miar ta miała na zestawie roboczym najwyższą średnią trafność przy podobnych słowach (95,0%). Liczą się ramki, których środek leży w słowie.

**Dwie liczby:**

- **trafność**: jak często X jest bliżej właściwego słowa, przypadek daje 50%, remis liczy się za pół
- **przewaga**: (odległość od niewłaściwego − od właściwego) / (ich suma). Jest potrzebna, bo na zestawie roboczym trafność szybko dochodzi do 90–100% i przestaje rozróżniać warstwy

Jednostką jest para słów, uśredniona po obu kierunkach głosów i obu słowach. Przedziały: 10 000 losowań par ze zwracaniem, osobno w grupach początek, środek, koniec.

**Rozstrzygnięcia:**

1. *Słowo ma wspólny obraz mimo innego głosu*, jeśli dolny koniec 95% przedziału trafności jest powyżej 50%. Ocena osobna dla każdego opisu.
2. *Warstwa, od której podobne słowa się rozchodzą*: pierwsza, od której przewaga jest większa niż w cechach dźwięku, a dolny koniec 99,7% przedziału tej różnicy jest powyżej zera w niej i w każdym dalszym opisie aż do wyjścia. Próg 99,7% uwzględnia 18 porównań. Jeśli takiej nie ma, raport powie, że jej nie znaleziono.
3. *Głos zanika* od pierwszej warstwy, w której dolny koniec 95% przedziału trafności głosu nie przekracza 50% i tak jest aż do wyjścia. Osobno podaje się, co wygrywa, gdy słowo i głos wskazują na co innego.

**Kontrole:** ta sama sieć z wagami przestawionymi wewnątrz każdej tabeli kodera (3 ziarna), 20 losowych przestawień etykiet słów, cisza przed słowem i po nim, sama długość słowa, druga miara (8 równych miejsc, bez odejmowania średniej), okno przesunięte o 80, 160 i 240 ms, słowo wewnątrz całego zdania z trzema głosami i granicami z generatora.

Kontrola jest nieudana, jeśli średnia z przestawionych etykiet wyjdzie poza 45–55% albo jeśli losowe wagi dadzą na wyjściu przewagę co najmniej taką jak prawdziwe.

## Test B

Próbki badanego słowa są we wszystkich zdaniach identyczne, skrypt przerywa pracę, gdy tak nie jest. Przy wskazówce po słowie identyczny jest też cały początek zdania.

**Ocena pisowni**: logarytm szansy, że model od 200 ms po początku słowa do 400 ms po jego końcu napisze całe słowo, zsumowany po wszystkich podziałach na kawałki, małej i wielkiej literze i momentach pisania. Liczy się **różnica ocen** dwóch pisowni, w jednostkach logarytmu naturalnego: 1 to około 2,7 raza, 2,3 to 10 razy.

**Wpływ podpowiedzi** to różnica ocen w zdaniach pasujących do pierwszego słowa minus w pasujących do drugiego. Wynik dodatni znaczy, że podpowiedź działa we właściwą stronę. Po zamianie ramek i pamięci tekstu między zdaniami ten wpływ dzieli się dokładnie na część ramek i część pamięci.

Jednostką jest para słów, uśredniona po głosach. Główny wynik obejmuje tylko te pary i głosy, w których model zapisuje jedno z dwóch słów w zdaniu bez podpowiedzi. Obok podaje się wynik dla wszystkich.

**Rozstrzygnięcia, osobno dla wskazówki przed i po:**

1. *Sąsiednie słowa wpływają na pisownię*, jeśli dolny koniec 95% przedziału wpływu jest powyżej zera **i** tak samo dla różnicy między wpływem właściwej i obcej podpowiedzi, wziętej z innej pary.
2. *Przeważają ramki dźwięku albo pamięć tekstu*, jeśli 95% przedział różnicy ich wpływów nie obejmuje zera. Przy wskazówce po słowie pamięć nie może nic wnieść, więc to jednocześnie sprawdzian metody: jej wpływ powinien być bliski zera.
3. *Podpowiedź rozstrzyga zapis*, jeśli model pisze właściwe słowo częściej niż w połowie zdań, a dolny koniec 95% przedziału przekracza 50%. Ktoś, kto zawsze pisze tę samą z dwóch wersji, dostaje dokładnie 50%.
4. *Warstwa, od której ten sam dźwięk ma różny opis*: pierwsza z różnicą większą od zera. Ponieważ uwaga sięga całego nagrania, samo „różny” niewiele znaczy. Dlatego obok podaje się wielkość tej różnicy względem różnicy między dwoma innymi słowami oraz czy opis pod podpowiedzią o tym samym znaczeniu jest bliższy niż pod podpowiedzią o innym. Ta druga liczba to znów trafność z przypadkiem 50%. Znaczenie podpowiedzi „da się odczytać” od pierwszej warstwy, w której dolny koniec 95% przedziału przekracza 50% i tak jest aż do wyjścia. Liczy się okno słowa. Okno przesunięte o 240 ms jest pomocnicze: przy wskazówce po słowie jego koniec styka się już z następnym kawałkiem zdania.

## Przewidywania

Zapisane po zestawie roboczym, przed końcowym:

1. Podobne słowa: trafność powyżej 85% już w samym dźwięku i powyżej 90% w warstwach 3–9. Przewaga rośnie co najmniej dwukrotnie między dźwiękiem a warstwą 7. Największa będzie w warstwach 7–13.
2. Rozejście według rozstrzygnięcia 2: między warstwą 2 a 5.
3. Głos nie zaniknie. Przy podobnych słowach w dźwięku wygra głos, a od warstwy 6–8 słowo.
4. W ciszy po słowie głębokie warstwy (13–15) będą nadal rozróżniać słowa.
5. Losowe wagi: trafność przy podobnych słowach spadnie poniżej 70% po kilku warstwach, a głos zostanie rozpoznawalny.
6. Wskazówka zmieni różnicę ocen we właściwą stronę w obu warunkach, średnio o 1–2. Przeważą ramki dźwięku, także gdy wskazówka jest przed słowem.
7. Zapisany tekst zmieni się rzadko: właściwe słowo w 50–65% zdań.
8. Opis tego samego dźwięku będzie identyczny w cechach i splotach, a różny od warstwy 1. Duża różnica pojawi się dopiero od warstw 9–11.
