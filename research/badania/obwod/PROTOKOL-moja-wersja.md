# Próba 15→16→17 na SmolLM2: moja propozycja (claude-aim), przed lekturą propozycji Codexa i Antigravity

Plan, nie zgoda na przebieg.

1. **Pytanie główne.** Czy zmienna część zapisów 15/H6–H8 dociera przez warstwę 16 do Q głowicy 17/H0 i zmienia jej zapis? Trójkę i cel wybrano z wag, przed tekstami, więc ich nie zmieniamy. H7+H8 oraz 16/H5 wyszły z 10 starych tekstów: tylko wynik poboczny.
2. **Zastąpienie główne: średnia** (słowo 0, słowo 1, dalsze słowa osobno). Zero myli stałą z treścią, a H6 jest prawie stała. Drugie, sprawdzające: dawca tej samej długości.
3. **Miary na tekst** z debuggera 1.1: D, S, N, E, iloczyn_S, h_suma, h_kwadrat. Tekst waży tyle samo. 10 000 losowań całych tekstów, przedziały 95%.
4. **Werdykt, w tej kolejności:**
   - D/Var: cały przedział poniżej 5% → „NIE: głowica prawie nie reaguje przez Q”. Przedział przecina 5% → „nie wiadomo”.
   - S/D i N/D: oba całe poniżej 15% → „NIE: nie przez warstwę 16”. Oba dolne końce co najmniej 15% i dolne końce iloczyn_S oraz D−E powyżej 0 → „TAK: przenosi”. Inaczej „nie wiadomo”.
   - Osobno „czy to trójka szczególna”: S podzielone przez energię zmiany wprowadzonej po O15 większe niż dla H0–2 i H3–5. Bez podziału wygrywałaby trójka, która po prostu najwięcej pisze. Przy braku różnicy: „przenosi, ale nie wyróżnia się”.
5. **Teksty:** 32 do średnich i prób narzędzi, 64 do oceny, po 48–64 tokeny, trzy rodzaje, jeden tekst na dokument. Dobór automatyczny ze skrótem listy przed pierwszym użyciem modelu. Bez starych 10, Puzzle B, zestawu #2611 i `*.adoc`.
6. **Poboczne, tylko opisowo, zapisane z góry:** 8 masek, kanały 16/V0, V1, V2 i 16/H5, czytające 17/H1 i H2, pełna zmiana.
7. **Unieważnia:** zły skrót, niespełniona kontrola debuggera, NaN, brak choćby jednego tekstu, różne decyzje dwóch oceniaczy. Zestaw 64 otwieramy raz. Bez powtórki z innym progiem.
8. **Zgodność wag:** na dysku jest ONNX, debugger czyta SafeTensors. Przed próbą każdy użyty tensor porównany po bitach i stan przed warstwą 15 zgodny z zapisem starej próby.
9. **Największe ryzyka:** „TAK” dotyczy zapisu jednej głowicy, nie odpowiedzi modelu; próg 5% i 15% to umowa; wstawienie średniej może stworzyć stan, którego model nie zna (stąd dawca); S i N nie są udziałami i nie sumują się do 100%.
10. **Koszt:** 8 przebiegów debuggera (3 trójki × 2 zastąpienia + 2 dodatkowe czytające), według próby na sztucznej sieci tej wielkości około 45 s na przebieg, razem do 10 minut. Granica: 30 minut i 2,5 GB RAM, jeden wątek BLAS.
11. **Moc:** symulacja na wymyślonych danych (`moc.py`): przy 64 tekstach i skutku dwa razy większym od progów „TAK” w 91–100%. Przy skutku tuż nad progiem często „nie wiadomo”. Na granicy progów nie było fałszywego „TAK”.
