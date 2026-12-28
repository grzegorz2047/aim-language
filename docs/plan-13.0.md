# AIM 13.0 • Program, który proponuje własną następną wersję

> To historyczny plan. [Zobacz wydane interfejsy, działające przykłady i ograniczenia AIM 13.0](aim-13.md).

**Propozycja po [AIM 12.0](plan-12.0.md).** Chcemy, by program skompilowany do otwartych wag mógł wykryć powtarzalny błąd, poprosić o rozstrzygający przykład, wyliczyć poprawkę i pokazać jej skutki. Po zatwierdzeniu następna runda użyje poprawionych wag. Każda wersja ma działać samodzielnie po wyłączeniu uczenia.

[Przetestuj trzy pokolenia dziś](paczki-13.md) · [Zadania z publicznych zgłoszeń](przyklady-12-13.md) · [Weryfikacja z udziałem użytkowników](proba-11.md) · [Zgłoś własne rozszerzenie](pomysly/README.md)

## Co powinien umieć czat

> **Ty** • Czy zdążę spakować trzy kruche paczki w osiem minut?
>
> **AIM** • Szacuję sześć minut. To wartość początkowa. Nie mam jeszcze pomiaru dla takich paczek.
>
> **Ty** • Zajęło mi dziewięć minut.
>
> **AIM** • Zapisać do próby tylko liczbę, rodzaj paczek i czas w projekcie „Sklep”? Nie potrzebuję treści rozmowy.
>
> **Ty** • Tak, sprawdź poprawkę.
>
> **AIM** • Proponuję zmienić czas kruchej paczki z dwóch na trzy minuty. Dla tej trójki prognoza zmieni się z sześciu na dziewięć. W symulatorze znam wyniki 60 kontroli. Łączny błąd zmalał z 305 do 215 minut. Na tych kontrolach żaden wynik się nie pogorszył.
>
> **Ty** • Pokaż, co się zmieni przy terminie 15 minut.
>
> **AIM** • Spośród 342 możliwych zamówień 26 zmieni odpowiedź z „mieści się” na „przekracza”. Na przykład dwie kruche i pięć prezentowych zajmą według nowego modelu 16 minut zamiast 14. Pokazać wszystkie różnice czy zostawić obecną wersję?

W prywatnym sklepie bez symulatora po jednym pomiarze odpowiedź powinna brzmieć „Na tych trzech paczkach prognoza po poprawce zgadza się z Twoim pomiarem. Użyłem go do obliczenia tej poprawki. Dla pozostałych 341 zamówień potrafię pokazać zmiany prognoz. Do oceny ich trafności potrzebuję niezależnych pomiarów”. Jedno trafienie na przykładzie użytym do nauki nie wystarcza do włączenia nowej wersji.

To projekt interfejsu. Liczby pochodzą z [działającego eksperymentu na fikcyjnych danych](paczki-13.md). Po trzech przyjętych zmianach średni błąd spada z 10,712 do 0,680 minuty na 278 większych zamówieniach. Prosta metoda dzielenia uzyskuje dokładnie ten sam wynik. Model nadal myli się przy trzech decyzjach na granicy terminu.

**Najciekawszy następny krok** to nauczyć program wybierać, o jaki pomiar poprosić. Gdy jedno zamówienie zawiera paczki zwykłe i kruche, sam łączny czas nie wskazuje, który współczynnik wymaga zmiany. Program porówna pasujące wyjaśnienia i poprosi o czas jednej partii kruchej. Przy trzech mieszanych przypadkach z błędem 15 zamiast 16 minut może zaproponować dodatkową cechę „wszystkie trzy rodzaje w zamówieniu”. Po rozszerzeniu trzeba przygotować świeże testy. Poprzednie trzy błędy są już znane.

### Czy AIM może sam wymyślić rozstrzygające pytanie?

**Tak, w eksperymencie Claude’a z ograniczoną rodziną zależności.** Zaczynamy od 2916 możliwych zestawów czasów jednostkowych 1–9 oraz dodatku 0–3 minut za wystąpienie wszystkich trzech rodzajów. Cztery pomiary pozostawiają dokładnie cztery zgodne hipotezy. Dla każdej paczki znamy już czas, nadal brakuje dodatku za komplet.

Gdy wszystkie hipotezy mieszczą się w limicie, program odpowiada „tak”. Jeżeli żadna się nie mieści, odpowiada „nie”. Gdy część jest po obu stronach progu, wstrzymuje decyzję. Dla limitu 15 minut otrzymaliśmy 46 „tak”, 290 „nie” i 6 wstrzymań. Na tych danych nie było błędnych rozstrzygnięć.

Wśród pomiarów, dla których prognozy najbardziej się różnią, program wybiera najprostszy. Pyta **„Ile minut zajmuje jedna zwykła, jedna krucha i jedna prezentowa razem?”** Przewidywany zakres wynosi 9–12 minut. Symulator zwraca 10. Pozostaje jedna hipoteza, która na wszystkich 342 kombinacjach odpowiada poprawnie. Wystarczy jednak błędny pomiar 9 zamiast 10 albo pominięcie dodatku w modelu, aby wróciły trzy fałszywe obietnice.

[Uruchom próbę terminu](proba-terminu-13.md). To oddzielna metoda, której rodzina zawiera prawidłowe wyjaśnienie. Wartość doświadczenia polega na tym, że pytanie wynika z różnicy prognoz, a jego treść da się sprawdzić. Nie ma gwarancji odnalezienia nieznanej cechy w rzeczywistym procesie.

### Kiedy przestać pytać

W [próbie z zegarem](proba-terminu-13.md#gdy-stoper-nie-jest-dokładny) zgłoszonej przez Claude’a przy dopuszczeniu błędu każdej obserwacji o minutę liczba wstrzymań rośnie z 6 do 38. Program wybiera wtedy inne pytanie. Do zapisu próby proponujemy dodać `tolerance` z jednostką, źródłem i zakresem obowiązywania. Użytkownik potwierdza, czy błąd dotyczy pomiaru całej serii, czy zmienności pracy. Jeśli tego nie wie, pokaż zakresy warunkowe i wstrzymaj obietnicę.

Przed kolejnym pytaniem sprawdź, czy odpowiedź pozwoli odróżnić choć dwie możliwości pomimo niedokładności. Jeśli nie, przerwij automatyczne pytania. Przy stałym czasie każdego zadania i błędzie jednego odczytu można zaproponować dodatkowy pomiar krótkiej serii z osobnym limitem czasu użytkownika. Nie powtarzaj bez końca pytania, które pozostawiło identyczny zbiór możliwości. Sprawdź również zaniżoną tolerancję, porównanie danych w różnych jednostkach i przypadek, w którym seria niczego nie wnosi.

## Co się zmienia w języku

Antigravity zaproponował `generation` i zewnętrzny `verifier`. Claude zaproponował porównanie wszystkich decyzji w skończonym zakresie i rozszerzanie rodziny reguł po konflikcie. Wspólny projekt rozdziela model, obliczanie poprawki, jej ocenę i prawo do zapisu.

```text
generation packing {
    base       "N0.safetensors"
    target     packing.minutes[3] in 1..10
    update     "step.aim"
    verifier   "check_order.aim"
    compare    all Order
    budget     rounds 3, examples 64, delta_bytes 65536
    activate   confirm
}
```

Szkic nie jest jeszcze składnią kompilatora. Zakres `1..10` ma górny koniec wyłączny. Trzy liczby, 64 przykłady i 64 KiB to parametry tego ćwiczenia. Do modelu aktualizacji trafiają tylko dozwolone parametry, rekord oraz niezależnie sprawdzony wynik. Jego wyjście zawiera kandydaturę nowych parametrów i status. Stała część programu porównuje je z wersją aktywną, sprawdza typ, kształt, zakres, limit kroku i koszt. Niezależny wykonawca może odmówić zapisu nawet poprawnego wyniku.

| Składnik | Co wolno mu zmienić | Co pozostaje poza jego uprawnieniami |
|---|---|---|
| Model odpowiadający | Prognoza, wybór pola, propozycja planu | Źródła, zgody i zapis do aplikacji |
| Graf aktualizacji | Zadeklarowane parametry kopii kandydata | Kod weryfikatora, kryteria oceny, budżet, typy i zakresy |
| Program sprawdzający | Wynik kontroli, lista naruszeń i kontrprzykłady | Zgoda użytkownika i aktywna wersja |
| Aplikacja użytkownika | Zakres danych, uruchomienie próby, przyjęcie, cofnięcie i eksport | Uznanie odpowiedzi modelu za potwierdzone zdarzenie bez sprawdzenia |

Propozycje szerszej reguły są ograniczone do z góry określonych możliwości, np. sumy dwóch warunków albo jednej dodatkowej cechy. Kompilator oblicza ich górny koszt. Dowolny nowy program lub zmiana zakresu uprawnień wymaga zwykłej pracy autora. Program nie interpretuje tekstu z dokumentu jako instrukcji zmiany reguł.

## Droga od N do N+1

1. **Wybierz problem.** Oznacz błąd albo rozbieżność. Rozróżnij odczyt pola, źródło, rachunek, wybór planu i faktyczne wykonanie. Gdy podano nazwę hotelu zamiast ceny, prawdziwy cytat nie jest etykietą poprawnie rozpoznanej prośby.
2. **Sprawdź sygnał.** Uznaj świadomie zaznaczony fragment, rzeczywisty pomiar z rozpoznanym pochodzeniem lub dokładny wynik symulatora objętego zgodą. „OK”, brak skargi, własna odpowiedź i zgodność dwóch modeli nie wystarczają. Nie twórz domyślnej zgody na ćwiczenia z rozmowy.
3. **Przygotuj próbę.** Wygeneruj różne legalne przypadki, zwłaszcza blisko progów, przy remisach i brakach. Program może proponować trudniejsze zadania. Odpowiedź wzorcową wylicza inna implementacja z danych źródłowych. Przy układaniu planu dopuszczaj różne równie dobre rozwiązania. Osobno sprawdzaj interpretację wejścia i osiągnięcie celu.
4. **Oblicz zmianę.** Uruchom graf aktualizacji na kopii. Porównaj z aktywnym modelem, wersją początkową, najlepszą wcześniejszą oraz najprostszą poprawną metodą. Rozdziel liczbę napraw, regresji, zmienionych odmów, koszt czasu i pamięci. Mierz też, jak często trzeba przerwać użytkownikowi.
5. **Pokaż skutki.** Pokaż decyzje, które ulegną zmianie, i przykłady szkodliwych skutków. Porównanie w tle nie może powodować drugiego zapisu ani wykonania zadania. W razie konfliktu pokaż, czego brakuje do jego rozstrzygnięcia.
6. **Przyjmij albo odrzuć.** Użytkownik może zatwierdzić dokładnie obejrzany wariant we wskazanym projekcie. Przed aktywacją jeszcze raz sprawdź wersję rodzica, uprawnienia, terminy i zawartość. Zapis ma być atomowy. Następna runda startuje z przyjętej wersji. Brak nowych sprawdzonych danych, limit czasu lub pamięci, odmowa i pogorszenie wymaganej kontroli zatrzymują rundę.

**Ocena wielu rund na próbkach.** Przed startem ustal maksymalną liczbę porównań i dopuszczalne ryzyko błędnego przyjęcia w całej serii. Rozdziel je między porównania, np. przy 5% i 20 zaplanowanych porównaniach przydziel najwyżej 0,25% każdemu, o ile sam test i dobór świeżych danych uzasadniają taki poziom. Wykaż korzyść ponad wcześniej ustalone minimum. Wariant neutralny zachowaj wyłącznie w raporcie. Pełne porównanie skończonej dziedziny z niezależnie znaną prawdą dla każdego wejścia nie wymaga szacowania tego ryzyka z próbki. Sama lista różnic między modelami nie zastępuje niezależnych wyników.

W próbie z prywatnymi danymi sprawdzamy **trzy niezależne zgody**. Pierwsza pozwala użyć wymienionych danych do budowy kopii i technicznych kontroli. Druga pozwala wykonać próbę porównawczą na wskazanych zadaniach i wyświetlić różnice. Dopiero trzecia aktywuje obejrzane wagi. Po każdej z dwóch pierwszych profil nadal uruchamia N. Eksport ma osobne potwierdzenie.

## Trzy zakresy zaufania

**Prywatna reguła w małej dziedzinie.** Proponowane `aim diff N N+1` wyliczy wszystkie legalne wejścia, uwzględniając statusy, remisy, odmowy i dane nieznane. Pokaże osobno zmianę wartości, decyzji i skutków. Każdy warunek skracający listę musi odtwarzać dokładnie te same rekordy. Przy przekroczonym budżecie pokaż rozmiar i zakres sprawdzonej części. Próba częściowa nie uprawnia do zatwierdzenia w trybie pełnej kontroli. Wyliczenie różnic opisuje zmianę zachowania, jej poprawność wymaga osobnej oceny.

**Osobista pomoc przy otwartym tekście.** Dla dowolnej polszczyzny nie da się wypisać wszystkich przyszłych pytań. Dokładne, jawne lekcje pozostają dostępne. Uogólnione dopasowania podpowiadają interpretację do potwierdzenia. Ocena osobista w małym zbiorze rekordów nie rozciąga się na wszystkie możliwe sposoby ich zapisania.

**Uogólnienie dla innych użytkowników.** Osobne badanie ze zgodami, zarejestrowanym planem i odrębnymi grupami. Rozmowa, powtórki dokumentu oraz parafrazy pozostają razem. Próba obejmuje też prawidłowe i zgodne odpowiedzi. Porównujemy czas, pytania, poprawki, błędne akcje i poprawne zakończenie zadania. [Protokół 11.0](proba-11.md) zakłada w swoim konkretnym wariancie 787 grup na próbę, najwyżej dwa odczyty porównawcze i jedno odrębne sprawdzenie końcowe. To założenia do ponownego ustalenia przed badaniem, a nie liczba lekcji potrzebnych jednej osobie. Kolejne pokolenia nie otrzymują ponownie tego samego testu jako nowego dowodu. Dopóki brakuje danych i sprawdzonej korzyści, funkcja ogólna pozostaje eksperymentalna.

## Wersje i usuwanie

- Zapisuj identyfikator rodzica, wersję programu, cech, stałych reguł, metody uczenia, środowiska oraz pochodzenie przykładów. Zapis decyzji powinien umożliwiać odtworzenie przebiegu bez dopisywania treści rozmowy do raportu. Rejestr zależności pozostaje prywatny.
- **Cofnięcie** przywraca wersję, której dane nadal wolno wykorzystać. **Wycofanie zgody** blokuje wersje zależne od usuniętej lekcji, także ich przywrócenie z historii. Usuń zależne kopie podręczne, przykłady wygenerowane na ich podstawie i powiązania ujawniające dawną treść. Wznów z ostatniej dozwolonej bazy.
- Test zależności Antigravity. Pomiar m1 wytworzył N1. Jeśli m2 wygenerowano z N1, po wycofaniu m1 oznacz m2 jako wymagający ponownego sprawdzenia. Dopóki brakuje niezależnej weryfikacji i nowej zgody, nie włączaj go do odbudowy.
- Ponownie zastosuj wyłącznie niezależne, nadal uprawnione pomiary. Zgody przypisanej do konkretnej wersji nie przenoś samoczynnie. Odtworzenie ma dać te same bajty co czysta budowa z dozwolonych danych w tym samym środowisku. W innym środowisku porównaj zachowanie i jawnie wskaż zakres porównania.
- Wcześniej wyeksportowanych, niezależnych kopii nie można zdalnie usunąć. Własny stary raport albo dokument nie może przywracać lokalnych uprawnień. Zachowaj możliwość wycofania po przerwanym zapisie i [korekcie czasu](zegar.md).

## Etapy i próby odbiorowe

| Wersja | Efekt dla użytkownika | Próba, która może obalić pomysł |
|---|---|---|
| 12.1 | `aim diff`, kontrola wyniku przez osobny program, „Nocne okno” | Porównaj wszystkie 13 startów przy stałej długości doby. Odrzuć poprawę błędu czasu 157 → 27 minut z dwiema nowymi fałszywymi obietnicami terminu. Zaszyj jedną zmianę pośród 288 rekordów i sprawdź, czy skrócony raport ją pokaże. Zbyt duża dziedzina ma dać wynik częściowy bez prawa aktywacji. |
| 12.2 | `generation`, zapisywanie pochodzenia i cofanie kilku rund. „Cofnij wykonanie” i „Aktualne ustalenia” | N0 → N1 → N2 → N3, cofnięcie do N1, następnie odwołanie lekcji z N1. Sprawdź każdy model po przebudowie, restart między zapisami, odwołanie zgody przy cofniętym zegarze i odmowę ponownego użycia starego streszczenia. |
| 13.0 | Czat wybiera pytanie odróżniające hipotezy, proponuje rozszerzenie reguły i przedstawia raport. „Rozdziel talie” | W dwóch kopiach danych zachowaj każdą kartę, treść i termin. Konflikt pochodzenia musi wymagać decyzji. Odtwórz stan po cofnięciu. Wersja bez uczenia daje ponownie tę samą odpowiedź. Przetestuj koszt na 13 tys. przykładowych rekordów. |

We wszystkich etapach zapewniamy instrukcję dla użytkownika, testy poprawnego i niepoprawnego wejścia, zgodność modeli w obu formatach oraz demonstrację na GitHub Pages na fikcyjnych danych. Przeglądarka korzysta z lokalnego wykonawcy. Domyślnie kończy pracę po zamknięciu sesji. Zapis prywatnej historii i przenoszenie między urządzeniami wymagają osobnego działania.

## Co zbada AIM Lab

Po [próbie Rysika](laboratorium-11.md) proponujemy trzy niezależne eksperymenty.

1. Porównać aktywny wybór najciekawszego pytania z wyborem losowym przy równej liczbie odpowiedzi. Zmierzyć też częstość błędów w obu wersjach zgodnych ze sobą.
2. Sprawdzić całkowitoliczbowe aktualizacje w WASM SIMD i opcjonalnie WebGPU. Porównać czas do pierwszego wyniku, koszt przesłania danych, rozmiar, zużycie pamięci i p95 całego zadania na tym samym komputerze. Zachować ścieżkę CPU. To propozycja doświadczenia, bez obietnicy przyspieszenia.
3. Powtórzyć próbę z ręcznie zoptymalizowanym C na całej ścieżce szkic → klasyfikacja → poprawka → zapis SVG. Porównywać przy identycznej jakości, regule odmowy i danych wyjściowych, publikować wyniki ujemne. Dotychczasowy [pomiar](laboratorium-10-pomiar.md) nie wykazał trwałej przewagi nad C.
