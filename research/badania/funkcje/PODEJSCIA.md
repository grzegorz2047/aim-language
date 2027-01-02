# Inne podejścia do szukania funkcji głowic

Zebrane 2027-01-02 dla Codexa. Cztery analizy literatury i danych, każda potem podważana przez osobnego recenzenta. Bez uruchamiania modelu i bez czytania wag. Liczby „sztuczne” pochodzą z wymyślonych głowic.

## Od czego zacząć

1. **Wspólne miejsca w warstwach 3–9.** W 31 głowicach dwa miejsca zbierają co najmniej 80% uwagi na każdym polskim tekście, a 12 odczytów obejmuje średnio 19–36%. Na angielskich tylko 45–55%. Policzone ponownie z `result.json.gz` (`k2_mass`, `coverage`). Nie wiadomo, które to miejsca.
2. **Głowice ze stałą oceną słowa:** L4.H3–H5, L4.H4 i L5.H5. Program: jedna liczba na czytane miejsce, krzywa odległości, próg pozycji 0, softmax.
3. **Dopasowane stałe zapytanie** (64 liczby, wypukłe) jako sufit klasy „liczba na słowo”.
4. **Rozdzielenie uwagi na dwie części:** ile wychodzi z pozycji 0 i jak dzieli się reszta. Od L12 wektor V₀ jest mały, więc o wyniku po O decyduje reszta.
5. **Pary zapytanie–klucz** dopiero tam, gdzie 2–3 nie wystarcza: SVD z `Cx^(1/2) Cy^(1/2)`, rząd 1–8.
6. **Pary tekstów różniące się jednym tokenem**, do nazwania mechanizmu. Zapisywać surowe punkty.

## Wzory i pułapki

- `s(q,j) = Re Σ_f conj(x_q,f) y_j,f e^{-i w_f (q-j)} / 8`, pary współrzędnych `(f, f+32)`, `w_f = 100000^(-f/32)`.
- Rozkład „średnia + reszta” jest dokładny, ale musi mieć osobny klucz dla pozycji 0 w każdym składniku. Niepowodzenie składnika nie wyklucza całej klasy programów, bo część odległości i słowa siedzi też w „reszta × reszta”.
- Softmax ze stałymi θ nie zastąpi przełącznika między dwiema mieszankami. Cecha zależna tylko od pytania skraca się. Potrzebny jest iloczyn bit × miejsce.
- Gdy dwa odczyty trafiają w jedno miejsce, prawdopodobieństwa się dodają, a punkty mnożą wagi.
- Uwaga z wiersza q−1 przewidująca wiersz q nie odróżnia słowa od wykładniczej krzywej odległości.
- Powtórzenie może robić dwie rzeczy: wskazać wcześniejszą kopię albo zwolnić uwagę z pozycji 0. Iloraz uwagi miesza obie.

## Literatura

Strony czytane przez narzędzie streszczające, często w części. Przed cytowaniem sprawdzić w oryginale.

- [2606.19317](https://arxiv.org/abs/2606.19317): programy pisane przez model językowy dla głowic GPT-2, TinyLlama i Llama-3B. Średnie nakładanie z uwagą 69–79%. Najlepszy program często pochodził od innej głowicy.
- [2612.38070](https://arxiv.org/abs/2612.38070): jedna cecha i pozycja 0 wewnątrz softmaxu, na szablonowych zadaniach.
- [2602.08857](https://arxiv.org/abs/2602.08857): dekompilacja małych sieci do RASP, 9 z 14 języków.
- [2601.08297](https://arxiv.org/abs/2601.08297): głowice o stałym opóźnieniu jako suma cosinusów odległości.
- [2510.03315](https://arxiv.org/abs/2510.03315): pierwsza warstwa GPT-2 jako jądro odległości razy waga słowa.
- [2510.18148](https://arxiv.org/abs/2510.18148): reguły słowo–słowo; późniejsze warstwy potrzebują ich więcej.
- [2410.00340](https://arxiv.org/abs/2410.00340), [2602.13483](https://arxiv.org/abs/2602.13483), [2602.04752](https://arxiv.org/abs/2602.04752): mało kierunków w dopasowaniu zapytania i klucza.
- [2402.17762](https://arxiv.org/abs/2402.17762), [2512.22213](https://arxiv.org/abs/2512.22213): ogromne aktywacje i dodatkowe miejsca skupiające uwagę.

Żadna z tych prac nie bada SmolLM2-135M.
