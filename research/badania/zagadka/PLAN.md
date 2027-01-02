# Zagadka: czemu wyłączenie wczesnych części poprawia kopiowanie. Plan 3, 1.01.2027

Zgoda właściciela: „Napiszę i sprawdzę program, potem jeden bieg w chmurze, do 90 minut. Bez PR”. Plan po krytyce trzech niezależnych sprawdzających i uwagach Codexa (#3000). Zasady ustalone przed biegiem.

## Co wiemy z zapisów
1. **„Hamulce”:** 12 najmocniejszych znanych części, których zamiana na zero poprawia kopiowanie: L0.H1, H2, H3, H6, H8; L1.H0, H2, H6, H7, MLP; L2.H3, H8. Jedenaście głowic powtórzyło się na ziarnach 1 i 31003. Lista nie jest pełna: L1.H1 też poprawia (o 1,6), opisujemy ją osobno.
2. W natach głowice poprawiają o 1,1–1,9, każda w co najmniej 28 z 32 ciągów (`checks/causes.json`). To nie złudzenie samej miary.
3. **Przy zamianie na średnią poprawa prawie znika:** najwyżej 0,18 nata dla głowic, 0,39 dla L1.MLP. Średnia pochodziła z tych samych ciągów, więc trzeba to powtórzyć na nowych.
4. **Model bez zmian kopiuje tu słabo i nierówno:** strata średnio 3,34 nata, od 0,70 do 10,80 w 256 ciągach. Im mniej L18.H6 patrzy na właściwe słowo, tym gorzej (korelacja −0,95). To związek, nie przyczyna.
5. Każdy ciąg zaczyna się tokenem 0. Pierwsze miejsce widzi tylko siebie, więc jego stan jest wszędzie taki sam. **Średnia go nie rusza, zero rusza.**
6. **Początek nie wyjaśni wszystkiego.** L2.MLP zamienione na średnią poprawia wynik o 1,08 nata (26 z 32), choć zamienione na zero psuje go o 11,7.

## Wyjaśnienia
- **A. Początek:** hamulec działa przez to, co zapisuje w pierwszym miejscu.
- **B. Stały dopisek:** działa przez to, co stale dopisuje przy zwykłych słowach.
- **C. Byle zmiana:** pomaga każda zmiana początku tej samej wielkości. C nie konkuruje z A, tylko je osłabia.
- **D. Token 0:** kopiowanie psuje sam znak początku.
- **E. Zamiana:** hamulce szkodzą losowemu kopiowaniu, a pomagają w zwykłym tekście.

## Próba 1, główna: gdzie działa hamulec
64 nowe ciągi, ziarno 31004. **Wszystkie 30 części warstw 0–2**, każda w czterech wersjach: zero wszędzie, zero tylko w pierwszym miejscu, zero wszędzie poza nim, średnia wszędzie. Miara: przewaga właściwego słowa, jak dotąd.

Udział początku i udział reszty to ich poprawa podzielona przez poprawę „wszędzie”. Przedziały 95% z losowania ciągów. Nazwy tylko dla 12 hamulców, sprawdzane w tej kolejności:
1. **nie powtórzył się:** poprawa „wszędzie” poniżej 1,0 albo jej przedział sięga zera
2. **niepewne:** przedział któregoś udziału szerszy niż ±0,2
3. **wystarcza każda z dwóch grup:** oba udziały co najmniej 0,7
4. **przez początek:** początek co najmniej 0,7, reszta najwyżej 0,3. Gdy reszta jest poniżej −0,3, dopisujemy „reszta przeciwnie”
5. **przez dalsze słowa:** odwrotnie
6. **przeciwne skutki:** któryś udział poniżej −0,3
7. **tylko razem:** oba od −0,3 do 0,3
8. **po części tu i tu:** pozostałe

Gdy w losowaniu ciągów łączna poprawa spada do zera, nazwa to „niepewne”. Podajemy też część działającą tylko przy obu grupach naraz.

- **A wygrywa,** gdy powtórzyło się co najmniej 8 hamulców i co najmniej 80% z nich działa przez początek.
- **B wygrywa** tak samo dla „przez dalsze słowa”, jeśli średnia daje skutek najwyżej 0,3.
- Inaczej wynik jest mieszany.

**Kontrola C:** do stanu pierwszego miejsca dodajemy zmianę o losowym kierunku (z całego stanu) i tej samej długości co usunięty zapis, 8 stałych losowań na hamulec. Osobno podwajamy zapis. Warunek wstępny: sam początek pomaga, z przedziałem powyżej zera.
- **nieswoisty:** średnia losowych zmian daje co najmniej połowę tej poprawy, a jej przedział, liczony po ciągach i losowaniach, leży powyżej zera
- **swoisty:** średnia poniżej połowy i żadne z 8 losowań nie dorównuje hamulcowi
- inaczej **niepewne**. C („nieswoiście”) albo jego przeciwieństwo ogłaszamy przy co najmniej 8 z 12. Pierwotne dwa losowania były błędem: na sztucznej sieci jedno dawało poprawę 1, inne 20.

## Próba 1b: czy chodzi o uwagę
Próba 1 mówi tylko, **gdzie** działa hamulec. Zapisana uwaga nie wystarczy: wagi sumują się do 1, więc mniej na początek znaczy więcej gdzie indziej.
- Zero w pierwszym miejscu, ale z uwagą L16.H0, L17.H3, L18.H6 i L18.H7 jak w modelu bez zmian. Liczymy łącznie hamulce, u których sam początek poprawia o co najmniej 1,0. Usunięta część poprawy z dołem przedziału co najmniej 0,5: **przez uwagę tych głowic**. Góra przedziału najwyżej 0,25: **nie przez nią**. Inaczej częściowo albo niepewne.
- Model bez zmian z zablokowanym patrzeniem na początek w tych głowicach, a dla kontroli w L18.H8. Samo pierwsze miejsce nadal widzi siebie.

## Próba 2: czy winny jest token 0
Te same słowa z czterema początkami: token 0, zwykłe słowo (inne dla każdego ciągu, spoza niego), bez początku, token 1 (`<|im_start|>`, tylko opis). Liczymy **te same słowa, 3–32 powtórki**, w każdej wersji.
- **Winny token 0:** model bez zmian lepszy o co najmniej 1,0, dół przedziału ponad 0,5, i przy zwykłym słowie, i bez początku.
- **Niewinny:** oba przedziały mieszczą się między −0,5 a 0,5.
- **Token 0 pomaga:** oba początki gorsze o co najmniej 1,0, góra przedziału poniżej −0,5. Inaczej nierozstrzygnięte.
- Mniejszej poprawy po hamulcach nie liczymy jako dowodu: gdy model kopiuje lepiej, jest mniej do poprawienia.

## Próba 3, tylko wstępny opis E
Wszystkie 32 zdania `REFERENCE` z `netdbg/causes.py`, token 0 na początku, miara od drugiego miejsca. Zero wszędzie dla 30 części. E zyskuje wstępne poparcie tylko wtedy, gdy brak 11 głowic-hamulców szkodzi zdaniom średnio bardziej niż brak pozostałych głowic warstw 0–2 (bez L1.H1), z przedziałem powyżej zera. Inaczej zostaje otwarte.

## Przed biegiem
- Osobny skrypt na `Batch`, bo obecne polecenia nie wyłączają części w jednym miejscu. Maski są dokładne tylko dla **pojedynczej** części.
- Bez początku obecny kod gubi jedno słowo, więc miejsca podajemy wprost i sprawdzamy, że są te same.
- Próba na sztucznych sieciach: część działająca tylko przez początek i działająca tylko dalej muszą dostać właściwe nazwy. Program `skrypty/zagadka.py` przechodzi 10 testów (`skrypty/testy.py`). Na losowej sieci z 30 warstwami zgadza się do 0,000005 z osobno napisaną wersją sprawdzającego (`skrypty/niezalezny.py`).
- Program sam sprawdza rachunek i pisze CHECKS OK albo FAILED. Przy FAILED nie ogłaszamy wyniku.

## Koszt
Około 280 warunków, czyli około 590 przebiegów po 32 ciągi i 31 krótkich. Szacunek: 30–50 minut w chmurze. Program najpierw mierzy jeden przebieg i staje przed pomiarem, gdy prognoza przekracza 75 minut. Po każdym bloku 32 ciągów zapisuje surowe liczby. Gdy policzy tylko pierwszy blok, wynik jest niepełny i nie ogłaszamy werdyktów. „norm0 L16” to długość stanu pierwszego miejsca na wejściu warstwy 16. Limit 90 minut i 6 GB. Jeden bieg, bez powtórki po zobaczeniu wyniku.

## Co byłoby nowe
Opisano już, że wczesne warstwy budują szczególny stan pierwszego miejsca, a wiele głowic na nie patrzy, także bez specjalnego znaku ([When Attention Sink Emerges](https://arxiv.org/html/2410.10781v1), [Massive Activations](https://arxiv.org/html/2402.17762v2)). W krótkim szukaniu (6 zapytań) nie znaleźliśmy pracy, która mierzy, że usunięcie **pojedynczych** wczesnych głowic poprawia w ten sposób kopiowanie. To nie dowód, że takiej nie ma.

## Ograniczenia
Jeden mały model i losowe słowa. Nawet wygrana A nie powie, co dokładnie w stanie początku przeszkadza.
