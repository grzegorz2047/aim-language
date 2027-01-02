# Drogi sygnału w debuggerze: specyfikacja 1

Cel: policzyć, którędy zmiana wybranych głowic warstwy s dociera do jednej głowicy r warstwy t (s < t).
Przypadek docelowy: s = 15, głowice 6–8, t = 17, r = 0. Tutaj tylko sztuczne sieci.

## Oznaczenia
- Słowa numerujemy od 0. Warstwa: x → uwaga (norm1, Q/K/V, RoPE, O) → x + uwaga → FFN (norm2) → x.
- Norma: y = x * scale(x) * n, gdzie scale(x) = 1 / sqrt(średnia(x²) + eps), osobno dla każdego słowa.
- A: przebieg bez zmian. B: wyjścia głowic źródłowych zastąpione, wszystko dalej aż do wejścia warstwy t policzone na nowo.
- Wszystko od warstwy s do głowicy r liczymy w FP64, z wag zrzutowanych z FP32. Stan przed warstwą s pochodzi ze zwykłego
  przebiegu FP32 i jest wspólny dla A i B.

## 1. Zastępowanie źródeł
Zastępujemy wyjście głowicy z = uwaga @ V (przed O), dla wszystkich słów.
- `zero`
- `srednia`: średnia z osobnych tekstów. Słowo 0, słowo 1 i słowa t ≥ 2 mają trzy osobne średnie. Średnia dla t ≥ 2 to średnia ze
  wszystkich takich słów wszystkich tekstów (każde słowo waży tyle samo). Średnia pochodzi z tekstów podanych osobno, nie z badanych.
- `dawca`: z drugiego tekstu o tej samej liczbie słów.
- `stala`: jeden podany wektor dla każdej głowicy.

## 2. Składniki
Stan przed warstwą t zmienia się o sumę: ΔH(s) (tylko źródła) + ΔFFN(s) + dla każdej warstwy l między s i t: ΔUwaga(l) + ΔFFN(l).
ΔUwaga(l) rozkłada się dalej na głowice. Składniki można łączyć w grupy. Grupy są rozłączne i razem dają wszystko.
Kontrola: suma składników równa się x_t(B) − x_t(A) do 1e-9 największej wartości.

## 3. Widoki
Dla każdego podzbioru grup U (najwyżej 6 grup, więc do 64 widoków): x_U = x_t(A) + suma ΔU.
Głowica r dostaje Q z x_U ze skalą normy policzoną na nowo, a K i V z A. Wynik: q (po RoPE), punkty przed softmax, uwaga, z oraz
zapis h = z @ O_r^T.
Osobno: pełna zmiana, czyli Q, K i V z x_t(B).
Kontrola liniowości: przy skali normy z A przyrosty q (przed i po RoPE) sumują się dokładnie, do 1e-9.

## 4. Miary
Dla każdego tekstu osobno, średnia po słowach t ≥ 2 (tekst krótszy niż 3 słowa odrzucamy z komunikatem):
- D = ||h(wszystkie) − h(żadna)||²
- S_M = ||h(tylko M) − h(żadna)||²
- N_M = ||h(wszystkie) − h(wszystkie bez M)||²
- pelna = ||h(pełna zmiana) − h(żadna)||²
- zgodność kierunku S: cos między h(tylko M) − h(żadna) i h(wszystkie) − h(żadna), liczony z sum iloczynów po słowach t ≥ 2
- to samo D, S, N dla q (po RoPE)
Gdy norma do cos jest zerem: None, nigdy zero. Nie liczymy ilorazów S/D ani przedziałów. To robi osobny program.

## 5. Kanały warstwy pośredniej
Dla warstwy l między s i t i zmiany jej wejścia: ΔUwaga(l) tylko przez V (Q i K z A) oraz tylko przez Q i K (V z A), dla wybranych
głowic. Suma tych dwóch nie musi równać się całości; resztę podajemy jako osobną liczbę. Można użyć takiej zmiany zamiast ΔUwaga(l)
przy widoku „tylko M”.

## 6. Małe rozszerzenia debuggera
- `L0.H0->L1.Q0<-Inne zdanie.`: połączenie widzi wynik części z innego zdania o tej samej liczbie słów (dotąd tylko `=off`).
- Zapis przebiegu (Trace) przechowuje q po RoPE.
- Wszystkie dotychczasowe wyniki bez zmiany bitów.

## 7. Zapis
JSON z wartościami dla każdego tekstu, listą grup, źródłem, sposobem zastąpienia, sumą SHA-256 tokenów i wersją kodu. Brak pomiaru to null.
Teksty różnej długości dopełniamy z prawej. Dopełnienie nie może zmienić żadnego wyniku ani wejść do średnich.

## Celowe błędy, które porównanie musi wykryć
K lub V z B zamiast A; skala normy z A w widoku; średnia dla słowa 0 użyta wszędzie; zamieniony dawca; słowa 0 i 1 w mierze; słowa
dopełnienia w mierze albo w średniej; ΔFFN(s) pominięte; zła grupa K/V głowicy; N policzone jak S; RoPE pominięte.
