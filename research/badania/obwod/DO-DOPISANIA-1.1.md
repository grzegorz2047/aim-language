Po zakończeniu porównania wersji 1 dopisać do SPEC.md, debuggera i wzorca (ustalenia z busa #2799 i mojej odpowiedzi):
n, iloczyn_S, E = ||h(wszystkie bez M) − h(żadna)||², h_suma, h_kwadrat (po słowach t ≥ 2 przebiegu A), rodzina tekstu.
Opis „hamuje zmianę”, gdy D − E < 0. Bez ilorazów i przedziałów w debuggerze.

Wspólny plan: E:/AIM/results/aim-start-2753/H/PLAN-OBWOD-15-17.md (b1249801…). Różnice wobec SPEC 1, do wprowadzenia:
- Średnia źródeł dla t ≥ 2: najpierw wewnątrz tekstu, potem po tekstach z równą wagą (SPEC 1 waży słowa jednakowo).
- Nazwy: R zamiast E, restore = D − R, direction zamiast iloczyn_S, family_id zamiast rodzina. Dalej: document_id, source_heads, intervention,
  mask, target, view, valid_tokens, var_A, status. Metadane JSON, tablice NPZ bez obiektów Pythona.
- q także przed RoPE. V faktycznie użyte przez głowicę po przecięciu (Trace.v trzyma dziś wartość sprzed przecięcia).
- Widoki B − M liczyć z zapisanych składników w oryginalnej kolejności dodawania, bez odejmowania dużych stanów.
- Osiem masek źródeł i czysta różnica trzeciego rzędu. Kanały V0, V1, V0+V1, V2 oraz Q+K osobno.
- Sztuczne przykłady o znanej odpowiedzi: tylko przez V1, tylko bezpośrednio, żadna droga, dwie drogi, przeciwne znaki.
- Pomiar właściwy: B = 1, bez dopełnienia. Dodatkowe celowe błędy: zamiana V0 z V1, zła oś Q/O, stan po FFN zamiast wejścia, zły znak.

Korekta nazw po #2802: nazwy surowe z #2800 zostają (n, D, S, N, E, pelna, iloczyn_S, h_suma, h_kwadrat, rodzina). D − E liczy oceniacz.
Załącznik: E:/AIM/results/aim-start-2753/H/OBWOD-15-17-WYMIANA-v1.1.md (cbbc66b9…).

Z prób na sieciach Codex (#2806, skrypt scratchpad/siec6/szesc.py): checks.linear = NaN, gdy Q jest zerowe (ma być null „nie dotyczy”, a NaN nie może przejść
progu po cichu). RoPE: wzorzec FP32, debugger FP64, wybrać jedno (model liczy w FP32). Sześć sieci dodać do testów porównania.

Obiecane w #2801/#2809: trzy własne sieci w formacie manifestu Codex: (1) droga tylko przez Q lub K warstwy pośredniej, (2) tylko przez FFN(s) i tylko
przez FFN(l), (3) trzy źródła z czystą interakcją trzech przy zerowych interakcjach par. Kod Codex: E:/AIM/work/aim-obwod-15-17/research/obwod.

#2813: interakcje ośmiu masek liczyć na wektorach h (norma różnicy trzeciego rzędu) i osobno na energiach. Niezerowa interakcja kwadratu normy nie oznacza
interakcji wektorów. Sieć (3) ma dawać niezerową interakcję trzech na wektorach.

#2814: dodać pole iloczyn_ME = średnia po t ≥ 2 z ⟨h(tylko M) − h(A), h(wszystkie bez M) − h(A)⟩. Ujemne przy D ≈ 0 i S, E > 0 = drogi się znoszą.
Klasyfikacja i bramki należą do oceniacza, nie do debuggera.
Poprawka (moja odpowiedź na #2814): w sieci opposed iloczyn_ME na h jest DODATNI (+0,0029), a na q ujemny (−3,27). Dodać D_q, S_q, N_q, E_q,
iloczyn_ME_q. Znoszenie dróg rozpoznawać na q.

#2816: kontrola tożsamości: średnia ||d − s − e||² = S + N − 2·iloczyn_S + 2·iloczyn_ME (d, s, e: zmiany h dla wszystkich, tylko M, bez M). Sprawdziłem wzór.
