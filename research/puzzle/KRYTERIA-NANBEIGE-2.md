# Puzzle · Zamrożone kryteria drugiej rundy na Nanbeige4.3-3B

Zapisane 31 grudnia 2026, **przed doborem liczb reguły i przed otwarciem nowych tekstów końcowych**.

## Pytanie

W [pierwszej rundzie](WYNIKI-NANBEIGE.md) powtarzanie okazało się rozłożone na wiele głowic. Czy **jedna reguła „co było potem”, z tymi samymi trzema liczbami dla wszystkich**, opisuje naraz 80 klocków?

Obraz z puzzli: nie szukamy już dwóch elementów, które do siebie pasują. Sprawdzamy, czy 80 elementów to ten sam kształt powtórzony wiele razy.

## Co wiemy z tekstów roboczych

- Wyłączenie 80 klocków zabrało 46% zysku na 16 ciągach roboczych. 80 losowych głowic zabrało 0,4% w jednym losowaniu.
- Tę regułę sprawdzaliśmy dotąd tylko w jednym z tych klocków, 38/27. Na tekstach końcowych pierwszej rundy usunęła 88% rozbieżności z modelem na ciągach i 26% na zwykłym tekście. Pozostałych 79 klocków jeszcze nie sprawdzaliśmy.

## Klocki

- **Zestaw główny: 80 klocków.** To pierwsze 80 z [kolejności](wyniki/nanbeige-dodatkowe.json) ustalonej na tekstach roboczych według uwagi na słowie po wcześniejszym wystąpieniu. Leżą w użyciach warstw od 2 do 43. To 57 różnych głowic, bo część powtarza się w obu przejściach.
- **Mocniejsza i słabsza połowa:** miejsca 1–40 i 41–80 w tej kolejności. Słabsza połowa ma własny warunek C8.
- Rozmiaru i listy nie zmieniamy po zobaczeniu wyników.

## Reguła

Postać z [trzeciej rundy](KRYTERIA-3.md) bez zmian. Wzór zależy tylko od tekstu, więc **wszystkie 80 klocków dostaje dokładnie ten sam wzór**.

1. Na tekstach roboczych sprawdzamy 245 trójek liczb z siatki pierwszej rundy. Dla każdej liczymy, jaką część wyniku każdego klocka odtwarza.
2. Do prób w modelu idą najwyżej 6 trójek: najlepsze według średniej z klocków i według sumy klocków, osobno dla ciągów, tekstu i obu razem.
3. Próby robimy na 16 ciągach i 16 fragmentach roboczych. Wygrywa trójka z największą średnią wierności z obu rodzajów tekstu. Przy remisie wygrywa wcześniejsza na liście.

**Na ciągach działają tylko dwie z trzech liczb:** początek i zgodne miejsce. Ciągi nie zawierają ważnych słów, więc trzecią liczbę sprawdza dopiero zwykły tekst.

**Do porównania liczymy też wersję z osobnymi liczbami dla każdego klocka.** Wybiera je krok 1, bez prób w modelu. Nie jest to „jedna reguła” i nie może uratować wyniku.

## Miary

- **Szkoda:** o ile rośnie błąd po zmianie, w natach. **Wyłączenie** zastępuje wynik klocka średnią z tekstów roboczych.
- **Naprawa:** jaka część szkody z wyłączenia znika, gdy klocki dostają regułę. 100% to tyle samo błędu co w oryginale. Przy więcej niż 100% model z regułą myli się mniej niż oryginał, dlatego jest też górna granica.
- **Rozbieżność KL:** jak bardzo podpowiedzi zmienionego modelu różnią się od podpowiedzi oryginału. 0 to brak różnicy.
- **Wierność:** jaka część rozbieżności KL znika dzięki regule. Punktem odniesienia jest łagodniejsze z dwóch wyłączeń, średnia albo zero. Liczymy ją na wszystkich miejscach pomiaru i osobno tam, **gdzie pierwsza podpowiedź oryginału jest błędna**.
- **Zgodność klocka z regułą:** jaka część uwagi głowicy pokrywa się ze wzorem reguły, od 0 do 100%.

Obok każdego procentu raport poda też szkodę i rozbieżność, które zostały.

**Miejsca pomiaru:** na ciągach druga połowa, czyli powtórka. Na zwykłym tekście tylko miejsca, w których bieżące słowo pojawiło się już wcześniej we fragmencie.

## Teksty końcowe

| Zestaw | Zawartość | SHA-256 tokenów |
|---|---|---|
| Ciągi, ziarno 32 | 64 ciągi, 1984 miejsca pomiaru | `5979e8ee9b416890a5cad39cff3c536af74223e66e0b841a4e115ce1011f1791` |
| Zwykły tekst | 48 fragmentów, każdy z innego artykułu, 5575 miejsc pomiaru | `ecd91d22e2a65cefaeef3960071caa922d7a27944992bbfccbead4a31cd9131a` |

Fragmenty to tokeny 1025–1280 artykułów `train` od 301. Wcześniejsze rundy brały stamtąd najwyżej 768 pierwszych tokenów. Pomijamy fragment, który ma 8 kolejnych słów wspólnych z artykułami 1–300, z częściami `validation` i `test`, z pierwszymi 768 słowami artykułów od 301. albo z innym wybranym fragmentem. Tematy artykułów mogą być znane z wcześniejszych rund, ale zdania są nowe.

## Warunki na ciągach

Tam, gdzie jest przedział, liczy się jego mniej korzystny koniec. To 95-procentowy przedział z 10 000 powtórzeń, w których losujemy **całe teksty**.

| Warunek | Próg |
|---|---|
| **C1. Zestaw jest ważny** | Wyłączenie zabiera co najmniej 20% zysku i szkodzi bardziej niż każdy z 20 losowych zestawów. |
| **C2. Naprawa** | Od 80% do 110%, z całym przedziałem w środku. |
| **C3. Wierność** | Co najmniej 80%. |
| **C4. Wierność tam, gdzie model się myli** | Co najmniej 50%. |
| **C5. Sam wzór nie wystarcza w dowolnych głowicach** | 80 klocków jest wyłączonych, a reguła trafia w 80 losowych głowic. W żadnym z 20 losowych zestawów naprawa ani wierność nie przekracza 25%. |
| **C6. Kontrole** | Model z regułą jest bliżej oryginału niż model z każdą z 6 kontroli. Przedział każdej różnicy KL leży powyżej zera. |
| **C7. Reguła pasuje do większości klocków osobno** | W co najmniej 60 z 80 klocków zgodność z regułą wynosi co najmniej 50% i jest większa niż z regułą bez premii za powtórzenie. |
| **C8. Reguła działa też w słabszej połowie** | Reguła trafia tylko w klocki 41–80, a 1–40 zostają bez zmian. Wierność wobec wyłączenia tych samych klocków średnią to co najmniej 50%. Gdy ich wyłączenie szkodzi mniej niż 0,01 nata, warunek jest nierozstrzygnięty. |

**Losowe zestawy** mają tyle samo głowic w tych samych użyciach warstw. Nie ma w nich miejsc 1–160 z kolejności ani tych samych głowic w drugim z dwóch przejść, bo one też częściowo pełnią tę rolę. Liczymy je na pierwszych 16 ciągach. W C5 i C7 decydują same wartości, bez przedziałów.

**Kontrole w C6 i T4:**

1. średnia,
2. zero,
3. ta sama reguła **bez premii za powtórzenie**: zostają początek i ważne słowa,
4. premia o jedno miejsce wcześniej, czyli na samym powtórzonym słowie,
5. premia o jedno miejsce później, czyli na drugim słowie po nim,
6. cudzy wzór: patrz na poprzednie słowo.

## Warunki na zwykłym tekście

| Warunek | Próg |
|---|---|
| **T0. Zestaw jest tu ważny** | Wyłączenie szkodzi o co najmniej 0,01 nata, licząc dolny koniec przedziału. Inaczej T0 i T1 są **nierozstrzygnięte**. |
| **T1. Naprawa** | Od 50% do 150%, z całym przedziałem w środku. |
| **T2. Wierność** | Co najmniej 50%. |
| **T3. Wierność tam, gdzie model się myli** | Co najmniej 50%. |
| **T4. Kontrole** | Jak C6. |

T2–T4 oceniamy zawsze. Do wiadomości podamy też zgodność osobnych klocków i 3 losowe zestawy z regułą na 16 fragmentach.

C4 i T3 są nierozstrzygnięte, jeśli oryginał myli się w mniej niż 100 miejscach albo w mniej niż 20 tekstach.

## Bity

**B1.** Program AIM z opisem i bez niego daje te same bity na wszystkich 112 tekstach końcowych. Program obejmuje **wszystkie użycia warstw z zestawu, od 2 do 43**. Wzór w AIM zgadza się z NumPy z dokładnością do 0,000001. Opis tylko dokłada do programu wzór i miary zgodności, a niczego w modelu nie podmienia.

## Ocena

**Ciągi**, w tej kolejności:

1. Nie przechodzi C1: pytanie zostaje bez odpowiedzi, a reszta liczb jest do wiadomości.
2. Nie przechodzi C2, C3, C4 albo C6: **jedna reguła nie wystarcza na ciągach**.
3. Przechodzą C1–C4 i C6, ale nie C7 albo C8: **jedna reguła zastępuje 80 klocków razem, ale nie opisuje większości z nich osobno**. Podamy, do ilu pasuje.
4. Nie przechodzi tylko C5: reguła zastępuje te klocki, ale ten sam wzór wywołuje powtarzanie także w innych głowicach. Nie wiadomo wtedy, na ile jest opisem.
5. Przechodzi wszystko: **jeden wzór patrzenia opisuje te 80 klocków na ciągach**.

Warunek nierozstrzygnięty nie daje wyniku pozytywnego.

**Zwykły tekst** oceniamy osobno:

- Nie przechodzi T2, T3 albo T4, albo T1 przy spełnionym T0: **jedna reguła nie wystarcza na zwykłym tekście**.
- Przechodzą T2–T4, a T0 nie: reguła jest tam wierna, ale nie wiadomo, czy klocki są tam ważne.
- Przechodzi wszystko: reguła działa także na zwykłym tekście. Dopiero wtedy wolno mówić o trzech wspólnych liczbach.

Bez B1 nie wolno pisać, że program AIM z opisem daje te same bity. Na C i T to nie wpływa.

**Koniec:** pomiar końcowy robimy raz i kończymy raportem, bez względu na wynik. Nie dobieramy po nim liczb, klocków ani nowej postaci reguły na tych tekstach.

## Czego wynik nie powie, nawet pozytywny

- Reguła mówi tylko, **gdzie** głowica patrzy, a nie co stamtąd przekazuje. To drugie nadal robią oryginalne wagi.
- Klocki wybraliśmy właśnie dlatego, że patrzą na słowo po wcześniejszym wystąpieniu. Samo trafienie w to miejsce na ciągach nie jest więc odkryciem.
- 80 klocków to na tekstach roboczych mniej niż połowa zysku z powtórki. Reszta zostaje nieopisana.

## Tylko do wiadomości

- Osobne liczby dla każdego klocka: o ile wierność jest wyższa niż ze wspólnymi.
- Osobne liczby losowo zamienione między klockami. Wspólnej reguły nie da się tak sprawdzić, bo wszystkie klocki mają ten sam wzór.
- Prawdziwe wzory modelu losowo zamienione między 80 klockami. To pokazuje, na ile klocki są wymienne.
- Mocniejsza połowa, klocki 1–40, ze wspólną regułą.
- Lista zgodności z regułą dla każdego z 80 klocków.

## Dopisane po doborze liczb, przed otwarciem tekstów końcowych

**Wspólne liczby dla 80 klocków:** początek 100, zgodne miejsce 10, ważne słowo 1. Premia za ważne słowo jest więc wyłączona. Liczba 10 leży na brzegu siatki, której nie rozszerzamy.

Sześć sposobów wyboru wskazało tylko dwie różne trójki. Wyniki prób w modelu na 16 ciągach i 16 fragmentach roboczych:

| Trójka | Naprawa, ciągi | Wierność, ciągi | Naprawa, tekst | Wierność, tekst |
|---|---:|---:|---:|---:|
| **100, 10, 1** | 95% | 94% | 33% | −2% |
| 300, 10, 2 | 74% | 77% | 26% | 9% |

**Przewidywanie:** C1–C4 przejdą. T1–T3 nie przejdą, bo na zwykłym tekście reguła nie zbliża modelu do oryginału. C7 jest zagrożone: na ciągach reguła odtwarza średnio tylko 29% zmienności wyniku pojedynczego klocka.

Wybór zapisuje [nanbeige-wiele-wybor.json](wyniki/nanbeige-wiele-wybor.json), SHA-256 `ad503ced81766df5eee3488174df157db1c798f223a2c8af072499d6aad716f9`.
