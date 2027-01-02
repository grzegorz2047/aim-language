# Detektor porządku: wynik na SmolLM2-135M-Instruct

31 grudnia 2026. Czytane były tylko wagi: bez tekstów, pobierania i uruchamiania modelu.

**W wagach jest porządek, ale prawie wyłącznie w głowicach uwagi.** Są to podobieństwa, a nie kopie, więc prawie nie skracają modelu. Pomagają za to zobaczyć, które części pracują razem.

Zapis 18/6 oznacza warstwę 18 i głowicę 6, licząc od zera.

## Czy można temu ufać

- Kod i progi zamrożono przed otwarciem wag (`SKROTY.sha256`).
- 10 kontroli z losowymi znakami nie dało ani jednego alarmu. Wszystkie wzory ukryte celowo w kopii wag zostały znalezione, w obu przebiegach.
- Trzy niezależne sprawdzenia własnym kodem potwierdziły główne liczby i poprawiły część wniosków. Poprawki są już poniżej.

## Co znaleziono

Próg mocnego podobieństwa to 0,7, a pełna kopia miałaby 1. Podane liczby są po wyrównaniu skali wag.

| Pytanie | Wynik |
|---|---|
| Głowice piszące to samo | 15 mocnych par, z tego 9 z odwrotnym znakiem. Najmocniejsza: 23/0 i 23/2 (0,89) |
| Głowice patrzące tak samo | 11 mocnych par. Najmocniejsza: 18/6 i 18/7 (0,91) |
| Głowice kopiujące | 14 mocnych: 7 dopisuje to, co czyta (np. 27/1, 29/2), 7 to odejmuje (np. 10/8, 11/6) |
| Głowice dopasowujące | żadna nie przekracza progu; najbliżej 5/6, 9/2 i 8/1 |
| Powtórzone neurony | żadna para nie przekracza progu |
| Wspólne kierunki w MLP | średnio 6,7%, 1,1% i 3,3% energii trzech macierzy |

- **Podobne są głównie sąsiadki.** Ze 113 par głowic piszących podobnie (od 0,3) 89 leży w tej samej grupie, czyli korzysta ze wspólnych K i V. 64 z nich mają odwrotny znak. Samo wspólne V tego nie tłumaczy.
- **Zysk na rozmiarze jest mały.** Zapisanie każdej mocnej pary raz oszczędziłoby najwyżej 0,6% parametrów, i to z błędem: 21–50% energii wyjścia zastąpionej głowicy by się różniło.

## Związek z obwodem kopiującym

Wcześniejsze badanie, uruchamiając model, znalazło obwód 16/0 → 17/3, 18/6, 18/7. Detektor widział tylko wagi i wskazał to samo miejsce:

- Po odjęciu wspólnych kierunków dwa najmocniejsze z 74 490 połączeń to **17/8 i 16/0 → wspólny klucz głowic 18/6–18/8**.
- 18/6, 18/7 i 18/8 piszą podobnie (0,73–0,81). 18/6 i 18/7 patrzą prawie tak samo (0,91), a 18/6 i 18/8 już słabiej (0,65).

Ten związek zauważyłem po obejrzeniu wyników, znając wcześniejszy obwód. To opis, a nie test z zapisanym wcześniej progiem.

**Dwie głowice do sprawdzenia:**

| Głowica | Co wiadomo z działania modelu | Czego nie wiadomo |
|---|---|---|
| 17/8 | Wyłączona sama szkodzi mało (0,30 nata), ale razem z 16/0 podnosi szkodę z 5,44 do 6,95. To wygląda na zapas dla 16/0. Dołączona do wyłączonych już czterech głowic nic nie zmienia (56,5% zysku zamiast 56,4%) | Czy potwierdzi się to na nowych tekstach |
| 18/8 | Nie znalazłem jej osobnego pomiaru | Czy zastępuje 18/6 i 18/7 |

Liczby z działania modelu pochodzą z wcześniejszego badania, z tekstów roboczych. Wynika z nich, że 17/8 nie tłumaczy części kopiowania, która zostaje po wyłączeniu obwodu. Z tych dwóch kandydatem zostaje 18/8.

Podobne wzory są też w dalszych warstwach: 19/3 → 20 i 22/1 → 23.

## Co było źle albo za mocno

- **Detektor ma ślepą plamę.** Pomija neurony o przeciwnych bramkach. Sprawdzający znalazł 18 takich lustrzanych par od 0,3 wzwyż, głównie w warstwie 17. Najmocniejsza ma 0,62, więc progu nadal nie przekracza żadna.
- **„Połączenia omijają MLP” to złudzenie.** Detektor porównuje cały blok 1536 neuronów naraz, a przy tej wielkości mocny wynik jest prawie niemożliwy. Pojedyncze neurony mają tysiące mocnych połączeń z głowicami.
- **Połączenie 24/1 → 28 (13,1) jest zawyżone.** Zależnie od sposobu liczenia wychodzi od 2,8 do 13,1.
- **18/6–18/8 nie są zamienne.** Jedna głowica za trzy zostawia 15–19% błędu, jeśli patrzenie i pisanie ocenia się osobno.

## Czego nie wiadomo

Podobieństwo wag nie dowodzi działania. Nie sprawdzano, czy model zniesie połączenie albo usunięcie tych głowic. Drobny porządek poniżej progów też może istnieć.

Po przebiegu doszedł plik `do_debuggera.py`, więc kontrola zamrożenia odmówi teraz ponownego uruchomienia `pomiar.py`. Zamrożone pliki są bez zmian.

Dane: `wyniki/raport.json`, `wyniki/kroki/`, a dla debuggera `wyniki/findings.json` (6790 wpisów).
