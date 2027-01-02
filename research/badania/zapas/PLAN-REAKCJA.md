# Czy zestawy z biegu 1 to czynny zapas? Plan, 1.01.2027, przed wynikiem

Zgoda właściciela: „Jeden krótki bieg w chmurze: czy to czynny zapas, czy błąd miary”. Jeden bieg, bez strojenia i bez powtórki po zobaczeniu wyniku.

- Model, miara (przewaga właściwego słowa) i zerowanie jak w biegu 1. **Nowe** 64 ciągi, ziarno 31002.
- Dla każdej części K z zestawu: S = reszta zestawu. f00 czysto, f01 bez K, f10 bez S, f11 bez obu, freeze = bez S, ale K pisze to co w czystym przebiegu. fixed10 = bez S, K liczone ze skalą wejścia z czystego przebiegu. Warstwy za K zawsze reagują.
- R = f10 − freeze, F = fixed10 − freeze, P = (freeze − f11) − (f00 − f01), I = R + P. szkoda = max(0, f11 − freeze) / R.
- Kontrole: powtórka zapisu K w obu tłach i zamrożona skala w czystym przebiegu, zgodność do 1e-6. Bez niej brak werdyktu.
- Porównawczo te same K po wyłączeniu innych części: zestaw 1 → L24.MLP, L25.MLP, L26.MLP; zestaw 2 → L12.MLP, L23.H3, L26.MLP, L29.H3. Tylko opis, czy reakcja jest szczególna dla zestawu.
- Podejrzany pomiar 704: S = L2.MLP, L0.H5, L9.MLP osobno, K = L28.MLP. Opis: zapis ze zwykłą i zamrożoną skalą, stosunek norm wejścia.

Nazwa K, ze średnich po 64 ciągach, błąd s liczony po ciągach, próg 0,2 jak dotąd:
- **czynny**: R i F ≥ 0,2 i większe od 2s, f10 − f11 ≥ 0,2 i większe od 2s, szkoda ≤ 0,5 także na ostrożnym końcu ±2s. Przy F/R < 0,5 dopisek „głównie przez skalę”, przy F/R > 2 dopisek „zamrożona skala zawyża”.
- **udział niepewny**: to samo bez ostrożnego końca
- **błąd miary**: zapis K wprost rośnie o ≥ 0,2 przy zamrożonej skali, a R < 0,2
- **bierny**: R < 0,2 i P ≥ 0,2
- **skala**: R ≥ 0,2, ale F < 0,2 albo niepewne
- inaczej **nierozstrzygnięte**

Zestaw jest czynny, gdy choć jedna część jest czynna. Pierwsza część zestawu nie może reagować, więc R = 0 jest tam kontrolą. Wynik dotyczy kopiowania w losowych ciągach i zerowania.

Zmiana przed biegiem: pierwsza wersja wymagała 0,5 ≤ F/R ≤ 2. Na sieci próbnej ze znanym czynnym zapasem (łańcuch) F/R = 0,25, więc reguła odrzucała prawdziwy zapas. Wyniku na SmolLM2 jeszcze nie ma.

Druga zmiana przed biegiem: gdy wyłączenie S nie pogarsza wyniku (f00 − f10 ≤ 2s), nazwą jest „brak straty do pokrycia”. W sieci próbnej z hamulcem R jest duże, ale nie ma czego zastępować.
