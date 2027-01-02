# Czemu wyłączenie wczesnych części pomaga: wynik

Jeden bieg w chmurze, 1.01.2027, zgodnie z zamrożonym `PLAN.md` (wersja 3). SmolLM2-135M-Instruct `12fd25f7`, debugger `6f23b2c`, `zagadka.py` `8da225da…`, ziarno 31004, 64 teksty, 313 warunków, 1918 s. Wszystkie kontrole rachunku przeszły. Bez powtórki. Sesja `session_015JReFVeviWufXFDQFSCuFQ`, `zagadka.json` `b450b6ac…` istnieje tylko tam. Pełny dziennik: `wynik/zapis-sesji.txt`, zgodny co do bajtu z sumą z chmury (`ff554b99…`). Liczby to zmiana szans właściwego słowa (log odds), plus oznacza lepsze kopiowanie.

## Werdykty według planu

| Pytanie | Werdykt |
|---|---|
| Czy poprawa wraca na nowych tekstach? | Tak, 12 z 12 części, od +1,8 do +3,8 |
| Którędy działa? | **Mieszany**: 3 przez początek, 3 przez dalsze słowa, 4 po części tu i tu, 1 wystarcza każda z grup, 1 niepewna |
| Czy pomaga byle jaka zmiana początku? | **Nie, zmiana jest swoista** dla 9 z 12. Pozostałe 3 nie działają przez początek |
| Czy przez uwagę czterech głowic kopiujących? | **Częściowo**: utrzymanie ich uwagi zabiera 39% [37; 41] poprawy |
| Czy winny jest znak początku (token 0)? | **Nierozstrzygnięte**: inne słowo +0,97 [0,38; 1,55], brak początku +0,73 [0,11; 1,34]. Próg wynosił 1,0 |
| Czy te głowice pomagają zwykłemu tekstowi? | **Brak poparcia.** Ich brak szkodzi zdaniom trochę mniej niż brak innych głowic: −0,065 nata [−0,114; −0,016] |

## Co najbardziej rzuca się w oczy (opis, bez werdyktu w planie)

**Poprawa pojawia się prawie tylko wtedy, gdy tekst zaczyna się tokenem 0.** Średnia poprawa po wyłączeniu jednej z 12 części:

| Początek tekstu | Średnio | Części z poprawą ponad 0,5 |
|---|---:|---|
| token 0 | +2,96 | 12 z 12 |
| zwykłe słowo | −1,56 | 0 |
| brak początku | −1,46 | 0 |
| token 1 | −0,75 | 2 (L0.H8, L1.H7) |

Średnie dla innych początków psuje L1.MLP (ok. −9). Bez niej nadal nie ma poprawy. Przy tokenie 1 sieć bez zmian kopiuje tak samo słabo jak przy tokenie 0, więc nie jest to zwykły brak miejsca na poprawę. Program nie policzył przedziałów dla tych liczb, a 12 części wybrano wcześniej właśnie na tekstach z tokenem 0. Przy innym początku hamulcami mogą być inne części.

**Dotyczy to także części działających przez dalsze słowa.** L2.H3 i L2.H8 pomagają, gdy nie piszą przy zwykłych słowach, ale tylko po tokenie 0. Średnia zamiast nich nic nie zmienia, więc piszą tam prawie to samo w każdym tekście.

**Sama wielkość stanu na początku nie tłumaczy poprawy.** L1.H7 i L2.H3 zmieniają pierwsze miejsce na wejściu warstwy 3 prawie tak samo (kierunek 0,999, długość −285 i −305). Pierwsza poprawia kopiowanie o 2,1, druga wcale. L1.H7 różni się tym, że jej zapis czytają jeszcze części warstwy 2.

**Wpatrywanie się głowic kopiujących w początek nie jest główną przyczyną.** Zasłonięcie im początku daje tylko +0,22 [−0,00; +0,44].

**Wyłączenie wszędzie naraz ukrywa duże przeciwne skutki.** L1.H4: początek +3,1, reszta −8,3. L0.H1: +3,8 i −6,3.

## Hipoteza do sprawdzenia

Części warstw 0 i 1 zapisują w pierwszym miejscu ślad tokenu 0. Głowice warstwy 2, zwłaszcza L2.H3 i L2.H8, odczytują go i dopisują to samo do wszystkich dalszych słów, a ten dopisek przeszkadza w kopiowaniu. Pasują do tego cztery powyższe obserwacje, ale hipoteza powstała po wyniku.

Test: usunąć zapis L1.H7 (i innych) tylko na początku, a zapisy L2.H3 i L2.H8 utrzymać jak w zwykłym przebiegu. Jeśli hipoteza jest trafna, większość poprawy zniknie. Druga próba: zasłonić początek tylko L2.H3 i L2.H8. Potrzebne nowe teksty i osobna zgoda.

## Zastrzeżenia

- Losowe słowa w jednym małym modelu, nie zwykły tekst. Wyłączanie zerem jest sztuczne. Ze średnią efekt głowic to najwyżej 0,25.
- Usunięcie zapisu tylko w jednej grupie miejsc też jest sztucznym stanem.
- Błąd programu bez wpływu na wynik: prognoza czasu (5,9 minuty zamiast 32) liczyła samą ocenę odpowiedzi, bez warstw. Blokada „ponad 75 minut” więc nie działała. Limit 90 minut działał osobno.
