# Drogi sygnału w debuggerze: specyfikacja 1.1

Uzupełnia SPEC.md (wersja 1). Wszystko, czego tu nie ma, zostaje jak w wersji 1. Ten plik zastępuje DO-DOPISANIA-1.1.md.
Zakres zamknięty: nowych pól i kontroli ponad tę listę nie dodajemy. Tylko sztuczne sieci.

## A. Liczenie
1. RoPE: cos i sin z tablic FP32, takich jak w zwykłym przebiegu modelu, rzutowanych na FP64. Tak samo w debuggerze i we wzorcu.
2. `srednia`: słowo 0, słowo 1 i słowa t ≥ 2 mają osobne średnie. Dla t ≥ 2 najpierw średnia wewnątrz tekstu, potem średnia po tekstach z równą wagą.
   Tekst bez słów t ≥ 2 nie wchodzi do tej trzeciej średniej. Brak danych dla potrzebnej średniej to błąd.
3. Stan każdego widoku to x_t(A) plus składniki dodawane w kolejności: ΔH(s), ΔFFN(s), ΔUwaga(l), ΔFFN(l), … Widoku „bez M” nie wolno liczyć przez
   odejmowanie od x_t(B).
4. Kanał (część 5 wersji 1) ma jedno znaczenie: widok kanału to A plus sama zmiana wybranych głowic wybraną drogą (V, Q i K razem albo całość), bez innych
   części grupy M. Nazwa `L16.V1` jako kanał oznacza wszystkie głowice grupy V1, `L16.V0+L16.V1` obie grupy.

## B. Pola dla każdego tekstu
`n` (liczba słów t ≥ 2), `rodzina` (podana przez użytkownika albo null), `h_suma` (wektor: suma h(żadna) po t ≥ 2), `h_kwadrat` (suma ||h(żadna)||² po t ≥ 2),
D, pelna jak w wersji 1. Dla każdej grupy M: S, N, cos jak w wersji 1 oraz
- `E` = średnia ||h(wszystkie bez M) − h(żadna)||²
- `iloczyn_S` = średnia ⟨h(tylko M) − h(żadna), h(wszystkie) − h(żadna)⟩
- `iloczyn_ME` = średnia ⟨h(tylko M) − h(żadna), h(wszystkie bez M) − h(żadna)⟩
To samo na q (po RoPE) pod nazwami `D_q`, `S_q`, `N_q`, `E_q`, `iloczyn_S_q`, `iloczyn_ME_q`.
Średnie i sumy tylko po słowach t ≥ 2 tego tekstu. Bez ilorazów, przedziałów, progów i werdyktów. Brak pomiaru to null.
Kontrola tożsamości na h i q: średnia ||d − s − e||² policzona wprost = S + N − 2·iloczyn_S + 2·iloczyn_ME (d, s, e: zmiany dla wszystkich, tylko M, bez M).

## C. Maski źródeł
Dla 1–3 głowic źródłowych: osobny przebieg B dla każdego podzbioru źródeł (do 8 masek, maska 0 = A; bit i = źródło i zastąpione).
Dla każdej maski h i q głowicy r w dwóch wariantach: Q ze stanu maski przy K, V z A (`Q`) oraz pełna zmiana (`pelna`). Dla każdej maski: D względem maski 0.
Interakcje na wektorach: dla każdej pary źródeł i dla trójki różnica mieszana, np. dla trójki
f(123) − f(12) − f(13) − f(23) + f(1) + f(2) + f(3) − f(0), i jej średni kwadrat normy po t ≥ 2. Osobno ta sama różnica mieszana policzona na liczbach
||h||² (`energia`). Interakcja energii nie oznacza interakcji wektorów i program ma to napisać.

## D. Zapis
JSON jak w wersji 1 oraz `wiersze`: płaska lista, jeden wiersz na tekst i grupę M, z kluczem document_id, rodzina, source_layer, source_heads, mask,
intervention, target, view, components, normalization i polami z części B, w nazwach z `exchange.py` Codex (E:/AIM/work/aim-obwod-15-17/research/obwod/).
Trace: słownik V faktycznie użytego przez głowicę po przecięciu połączenia ((warstwa, głowica) -> V). Trace.v bez zmian.

## E. Poprawki z recenzji wersji 1 (debugger)
1. Opis N w README i w poleceniu: N to kwadrat odległości dwóch zapisów (wszystkie grupy i wszystkie bez tej). Nie mówi, czy zmiana maleje. Może być
   większe od D. Ile zostaje bez grupy, mówi E.
2. Zerowe Q odbiorcy: kontrola liniowości = null „nie dotyczy”, gdy i błąd, i skala są zerem. Prawdziwe NaN w danych ma być błędem, nie może przejść po cichu.
3. Nowa kontrola: Q w widoku ze wszystkimi grupami = Q pełnej zmiany, do 1e-9.
4. raw(): przed liczeniem oszacować pamięć i odmówić z jasnym komunikatem powyżej 1 GB.
5. `L1.H2.uwaga` i `L1.MLP.uwaga` mają być odrzucone. `.uwaga` tylko po nazwie warstwy.
6. Zły plik ze stałą: polski komunikat, bez śladu Pythona i bez angielskiego tekstu NumPy.
7. Komunikaty polecenia używają nazw opcji (--srednia-plik, --stala-plik, --dawca). Przy złej długości dawcy: numer tekstu i obie liczby tokenów.
8. Wydruk kanału w dwóch wierszach: wielkości zmian w warstwie pośredniej i skutek w głowicy r. To kwadraty długości, nie sumują się.
9. Brak kierunku przy zerowej zmianie: „brak zmiany”, nie „nie zmierzono”. Uwaga, gdy dawca jest tym samym tekstem.
10. --ile poniżej 1 odrzucone. Zapis JSON wspominany tylko przy --zapisz.
11. Przy --rozmowa napisać, że miara obejmuje też słowa szablonu.
12. Obiekty Piece sprawdzane jak nazwy, długość texts i rodzin sprawdzana przed liczeniem.

## F. Sztuczne sieci o znanej odpowiedzi (sieci.py)
Format jak w fixture.py Codex: pliki NPZ bez obiektów, nazwy wag SafeTensors, `ids`, `position_ids`, manifest JSON z SHA-256. Te same rodzaje kontroli odtworzenia.
1. `via_q`, `via_k`: zmiana źródła dociera do Q odbiorcy tylko przez Q (albo tylko przez K) warstwy pośredniej. Kanał V równy 0, droga bezpośrednia i obie FFN równe 0.
   Uwaga warstwy pośredniej nie może być równomierna.
2. `via_ffn_s`, `via_ffn_l`: jedyna droga przez FFN warstwy źródłowej (albo pośredniej). Zapis źródła sam nie zmienia Q odbiorcy.
3. `trzy_razem`: trzy źródła, różnica mieszana trójki na wektorach h i q niezerowa, wszystkie pary i pojedyncze źródła dokładnie 0. Wskazówka: iloczyn trzech
   wielkości równych zero w A, przez silu(gate)·up w FFN(s) i FFN(l); silu(0) = 0.
4. `energia_bez_wektora`: interakcja na ||h||² niezerowa, a różnica mieszana wektorów zero (do zaokrągleń).
Każda sieć ma w manifeście oczekiwania: które wielkości mają być zerem, a które wyraźnie niezerowe (z granicą), oraz dlaczego.
Sześć sieci Codex (E:/AIM/results/aim-start-2753/H/obwod-15-17-etap0/networks) wchodzi do tego samego porównania.

## G. Dodatkowe celowe błędy, które porównanie musi wykryć
RoPE z tablic FP64; średnia ważona słowami zamiast tekstami; zamiana grup V0 i V1; zła oś wag Q albo O; stan po FFN zamiast stanu wejściowego uwagi;
przeciwny znak składnika; E policzone jak N; iloczyn_ME policzony jak iloczyn_S; zamienione bity masek; interakcja energii podana jako interakcja wektorów.

Uwaga do C (#2822, bez zmiany definicji): `energia` to różnica mieszana ||h||². Codex liczy ||h − h0||². Przeliczenie: energia(||h||²) =
energia(||h − h0||²) + 2·średnia⟨h0, różnica mieszana wektorów⟩.
