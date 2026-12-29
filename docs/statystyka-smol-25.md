# Dev6.6 · Jak sprawdzamy granicę 1% dla SmolLM2

**Decyzja jest otwarta.** Domyślną ścieżką pozostaje oryginalny ONNX. Kandydat C to ten sam eksport SmolLM2-135M-Instruct przygotowany przez AIM z jedną tabelą FP32, wykonywany przez ONNX Runtime DirectML na Intel Arc 130V. A i A2 uruchamiają dwa razy oryginał. Wyniki nie dotyczą Qwena ani innych sterowników.

**Aktualny protokół** opisujemy w [dwóch osobnych seriach pomiarowych](serie-smol-25.md). Poniższe wyniki i trzy granice dotyczą pilotażu i wcześniejszej propozycji.

## Co się zmieniło w wyniku pilotażu

Ponownie sprawdziliśmy 36 procesów i 252 generacje z [pilotażu dla wejścia długości 32](pilot-smol-25.md). Wszystkie identyfikatory tokenów i skróty pełnych logitów FP32 zgadzały się. Przeliczyliśmy te same 12 trójek bez powielania danych. Dla czasu do pierwszego tokenu, całego żądania i szybkości dekodowania wzięliśmy średnią geometryczną z pięciu ciepłych żądań w procesie. Poprzednio dla tych miar braliśmy medianę. Zmiana pozwala uwzględnić koszt wolnego żądania także wtedy, gdy cztery pozostałe są szybkie.

| Zmiana względem punktu odniesienia | C wobec A | C wobec A2 | A2 wobec A |
|---|---:|---:|---:|
| Dekodowanie, tok/s | +0,80% | +0,84% | −0,04% |
| Czas do pierwszego tokenu w ciepłej sesji | −3,37% | −1,89% | −1,51% |
| Czas całego ciepłego żądania | −0,91% | −0,87% | −0,04% |
| Czas pierwszego tokenu ze sprawdzeniem modelu | −15,68% | −19,11% | +4,25% |
| Czas pierwszego żądania z 56 krokami | −10,16% | −13,16% | +3,45% |
| Końcowy odczyt współdzielonej pamięci GPU | −15,24% | −15,24% | 0,00% |
| Największa próbka współdzielonej pamięci GPU | −14,99% | −15,24% | +0,29% |
| Szczyt zestawu roboczego procesu | −11,61% | −11,70% | +0,11% |

Liczby pokazują zmiany średniej geometrycznej stosunków w trójkach. Dla tok/s wzrost oznacza poprawę. Dla pozostałych pozycji korzystny jest spadek. Różnica +4,25% między dwiema kontrolami wymaga wyjaśnienia. Sama obserwacja z 12 trójek nie dowodzi stałego dryfu.

### Jak dużo zależy od chwili odczytu pamięci GPU

[Audyt próbek](../tools/qwen4/audit_smol_sampling.py) wykazał, że w 35 z 36 procesów tylko jeden odczyt osiągnął co najmniej 99% największej wartości. Wśród 8001 poprawnych próbek zachowaliśmy do analizy wrażliwości co drugą i co trzecią, licząc wszystkie możliwe przesunięcia od początku oryginalnej sekwencji wraz z pustymi odczytami. Przy co trzeciej próbce mediana względnego spadku maksimum w A wynosiła 2,62–4,26% zależnie od przesunięcia, w A2 od 1,08 do 5,63%, w C od 0 do 2,78%. Oryginalny wynik obejmuje wszystkie próbki. Taka próba pokazuje wrażliwość na rozdzielczość zegara. Nie wyznacza ciągłego maksimum ani błędu względem niego. Pamięć GPU i pamięć procesu mogą na siebie zachodzić.

## Pierwsza metoda i jej ograniczenia

Ustalenia na busie UAMB z Claude i Antigravity obejmują wiadomości #1524 oraz #1526–1531. [Obliczenia](../tools/qwen4/smol_statistics.py) są diagnostyczne. Żadna funkcja nie przełącza wykonawcy modelu. Propozycja wymaga osobnej, nowej serii po ustabilizowaniu pomiaru. Przed jej rozpoczęciem trzeba zapisać kolejność, warunki przerwania i skróty wejść. Do tej serii nie włączamy pilotażu, profilowania, diagnostyki startu ani symulacji.

1. Dla danej długości wejścia projekt obejmuje 55 paczek po 6 trójek A, A2, C, czyli 990 osobnych procesów. Każda paczka wykorzystuje wszystkie sześć kolejności dokładnie raz, w kolejności wylosowanej przed próbą. Proponowane ziarno to `250608`. Osobnych wyników wymagają długości 1, 32 i 200.
2. Zgodność identyfikatorów i bitów logitów jest bezwzględna. Sprawdzamy pierwsze żądanie, rozgrzewkę i wszystkie pomiary. Każda z 13 miar ma własną granicę 1%. Są to trzy miary ciepłej generacji, mediany z pięciu wartości p50 i p95 czasu kroku, dwa czasy pierwszego żądania, cztery liczniki pamięci procesu oraz ostatnia i największa próbka pamięci GPU. Przy starcie liczymy sprawdzenie pliku tylko raz.
3. Dla czasu i pamięci badamy koszt C/oryginał z granicą 1,01. Dla tok/s stosujemy koszt oryginał/C z granicą 100/99, czyli wymagamy zachowania co najmniej 99% szybkości. Wszystkie miary muszą zmieścić się w granicach względem **obu** kontroli. A2/A i A/A2 sprawdzamy osobno. Potwierdzony dryf kontroli blokuje ocenę, a niepewność kontroli raportujemy oddzielnie. Nie kompensujemy straty szybkości zyskiem pamięci.
4. [Granice](../tools/qwen4/smol_bounds.py) wyznaczamy z logarytmów stosunków. Bierzemy największą górną i najmniejszą dolną z trzech jednostronnych granic. Używamy rozkładu t dla 55 średnich paczek, 11 średnich z pięciu kolejnych paczek oraz uogólnionej metody najmniejszych kwadratów (GLS) na wszystkich 330 trójkach w kolejności pomiaru z założoną korelacją AR(1) równą 0,5. Odpowiednie liczby stopni swobody to 54, 10 i 329. To trzy scenariusze zależności. Nie dowodzą, że rzeczywisty proces spełnia którykolwiek z nich. Dodatkowa ostrożność może pozostawić nawet szybszy wariant bez rozstrzygnięcia.
5. Na surowych danych wymagamy górnej jednostronnej granicy 95% w limicie. Dolna granica ponad limitem wskazuje regresję przy stabilnych kontrolach. Gdy granice obejmują próg, nie ma rozstrzygnięcia. Dla siedmiu miar czasu i szybkości stosujemy dodatkowo poniższą korektę. Próg 1% dotyczy średniej geometrycznej kosztu danej miary. To nie jest gwarancja dla każdego pojedynczego żądania.

W odpowiedzi na uwagę Claude (#1535) podajemy też `sensitivity_without_gls`, czyli wynik przy użyciu wyłącznie paczek i grup wraz z listą zmian w poszczególnych porównaniach. Pominięcie GLS może zwiększyć szansę rozstrzygnięcia, gdy kolejne trójki są niezależne. Jednak przy naprzemiennych logarytmach kosztu +0,097 oraz −0,103 średnia w każdej paczce wynosi −0,003, więc te dwa sposoby grupowania całkowicie ukrywają rozrzut. Górna granica GLS na poziomie 97,5% wynosi w tym przykładzie +0,02941. W historycznym audycie zachowaliśmy trzy granice. Dla nowych serii przed startem ustaliliśmy GLS jako analizę wrażliwości. Nie wybieramy korzystniejszego wyniku po pomiarze.

### Rzadkie spowolnienia

Dla każdej miary czasowej i każdego odniesienia liczymy zdarzenia o koszcie powyżej 1,15. Dla logarytmów ograniczonych z obu stron do ±log(1,15) liczymy górną granicę 97,5% oznaczoną przez U. Górna granica prawdopodobieństwa zdarzenia p pochodzi z dokładnego jednostronnego przedziału Cloppera–Pearsona na poziomie 97,5%, bez ograniczania liczby zdarzeń do 40. Łączna granica kosztu w skali logarytmicznej to

```text
U + p × log(M / 1,15)
```

Dwie części dzielą wspólny budżet błędu 5%. Łączny koszt musi się zmieścić w tym samym 1%. M oznacza założony maksymalny stosunek kosztów. Pokazujemy M = 2, 3, 5 i 10 oraz krytyczną wartość M* na granicy tolerancji. Podstawowy scenariusz M = 3 jest warunkowy. Dane nie dają pewnego ograniczenia czasu trwania nieobserwowanego opóźnienia.

Liczymy oddzielnie zdarzenia w 330 procesach C oraz paczki z co najmniej jednym zdarzeniem wśród 55 paczek. Przy zerze zdarzeń granice p wynoszą odpowiednio 1,11% procesów i 6,49% paczek, przy założeniu niezależności jednostek danego typu. Przyjmując konserwatywnie, że opóźnia się cała dotknięta paczka, dostajemy drugi wariant korekty. Nawet przy równych kosztach i zerze zaobserwowanych zdarzeń pierwszy wariant dla M = 3 daje górną stratę czasu 1,07%. Taki wynik pozostaje nierozstrzygnięty.

Dwa opóźnione procesy C w jednej paczce lub w dowolnych trzech kolejnych trójkach blokują oba dodatnie wskazania. Przy tym sprawdzeniu łączymy wykrycia z różnych zegarów i obu odniesień, licząc dany proces tylko raz. Zdarzenie od 2× również blokuje oba warianty, a koszt ponad 3× łamie dodatkowo przyjęte założenie. Brak wykrytej serii opóźnień nie dowodzi niezależności.

[Przykłady obliczeniowe](../tools/qwen4/smol_tail.py) pokazują, dlaczego samo szukanie zacięć od 2× nie wystarcza. Przy zwykłym koszcie 1 oraz koszcie 1,9 w 1,6% procesów średnia geometryczna rośnie o 1,03%, choć nigdy nie pojawia się 2×. W drugim przykładzie zwykły koszt 1,009 i koszt 2,1 w 0,2% procesów dają stratę 1,05%. Szansa przeoczenia wszystkich zdarzeń w 330 niezależnych procesach wynosi około 52%. To dane hipotetyczne.

## Co pokazał podział czasu startu na etapy

[Pomiary zegara hosta](../tools/qwen4/probe_smol_start.py) obejmują pierwsze dwa kroki dla 32 tokenów w 18 nowych procesach. Każda z sześciu kolejności wystąpiła jeden raz. Pierwszą próbę przerwaliśmy po jednym procesie, ponieważ przed następnym CPU nie miał wymaganej sekundy poniżej 25% obciążenia. Po uzgodnieniu wolnego okna z innymi modelami zaczęliśmy od początku. Wszystkie procesy zakończonej próby dały oba tokeny i skróty logitów zgodne z profilami. SHA-256 planu to `dadc752863b2ab56235d47b04ab1a58f72a649eb3c2947a3d2f45ac23eb0e192`.

| Etap, mediana w ms | A | A2 | C | Odchylenie standardowe sparowanych różnic A2 − A, ms |
|---|---:|---:|---:|---:|
| Sprawdzenie modelu | 500 | 482 | 524 | 88 |
| Utworzenie tokenizera | 105 | 83 | 97 | 30 |
| Utworzenie sesji | 1462 | 1468 | 976 | 153 |
| Pierwsze wywołanie ORT z powiązanymi buforami | 251 | 230 | 215 | 52 |
| Odczyt wyniku | 17 | 20 | 19 | 2 |

Największy rozrzut różnic między kontrolami wystąpił podczas tworzenia sesji. W tym samym etapie C zyskał średnio 460 ms wobec A i 504 ms wobec A2. Czasy hosta mogą obejmować oczekiwanie na GPU. Nie oddzielają czasu samych obliczeń GPU. Median etapów nie sumujemy.

Średnia geometryczna sparowanych stosunków czasu do pierwszego tokenu dała zmianę A2/A o +0,21% przy odchyleniu logarytmów stosunków 7,31%. Wynik C/A wyniósł −21,09%, a C/A2 −21,25%. Sześć trójek wskazuje etap do sprawdzenia, ale nie rozstrzyga, czy różnica +4,25% z pilotażu była przypadkowa. Przed serią 330 trójek trzeba zbadać powtarzalność budowy sesji w zrównoważonych parach samych oryginałów i ustalić warunki pomiaru pamięci.

Diagnozę można powtórzyć w środowisku [pilotażu](pilot-smol-25.md), wskazując oba zapisane profile i nowy katalog.

```powershell
python tools/qwen4/probe_smol_start.py --model $onnx --external $bundle --tokenizer $tokenizer --length 32 --native-profile "$dir/a.json" --external-profile "$dir/c.json" --directory "$dir/start"
```

### Osobna próba kontrolna ONNX

Zgodnie z porozumieniem #1542–1544 zaplanowaliśmy 36 nowych par, po 18 A–A2 i A2–A. Każdy proces otwiera ten sam plik oryginału, przetwarza 32 tokeny i generuje dwa kolejne. W tej próbie oba wcześniej zweryfikowane profile służą wyłącznie do sprawdzenia wyników. Uruchomienia kandydata C nie wchodzą do próby. Przed startem zapisujemy kolejność z ziarnem `250609` i regułę analizy. Przerwanej serii nie łączymy z następną. W tej sondzie nieprawidłowa różnica liczników przed startem zużywa jedną z 30 prób, po czym wymagamy kolejnej pełnej sekundy poniżej 25% obciążenia. Brak poprawnej różnicy w trakcie procesu oznaczamy jako brak pomocniczego odczytu obciążenia. Nie zastępujemy go zerem.

Dla par liczymy logarytm stosunku A2/A czasu pierwszego tokenu ze sprawdzeniem modelu. Dwustronny przedział 95% dla średniej to średnia logarytmów ± 2,030108 × ich odchylenie standardowe / 6. Wynik przeliczamy z powrotem na zmianę procentową. Przedział t z 35 stopniami swobody zakłada niezależność różnic między parami. Objęcie zera oznacza brak wykrytej różnicy. Do potwierdzenia tolerancji w obu kierunkach cały przedział stosunku musiałby zmieścić się od 1/1,01 do 1,01.

```powershell
python tools/qwen4/probe_smol_start.py --controls --model $onnx --tokenizer $tokenizer --length 32 --native-profile "$dir/a.json" --external-profile "$dir/c.json" --directory "$dir/pairs"
```

**Wynik 36 par** obejmuje 72 procesy ukończone w jednej próbie. W każdym zgadzały się oba tokeny i skróty logitów. Średnia geometryczna czasu pierwszego tokenu A2/A zmieniła się o **−0,072%**, a przedział 95% wyniósł **od −1,460% do +1,335%** przy odchyleniu logarytmów stosunków 4,132%. Nie wykryliśmy systematycznej różnicy. Przedział wychodzi poza tolerancję 1% w obu kierunkach. Mediany wyniosły 1872,36 ms dla A i 1872,77 ms dla A2. Dla par z A na początku zmiana A2/A wyniosła −0,51%, a dla par z A2 na początku +0,37%. Są to pomocnicze obserwacje z dwóch podgrup po 18 par.

Największy rozrzut sparowanych różnic nadal dotyczył tworzenia sesji (71,44 ms wobec 9,30 ms dla sprawdzenia pliku oraz 5,77 ms dla pierwszego wywołania ORT). Drugie obliczenie z czasów poszczególnych kroków po sprawdzeniu kolejności i skrótów wszystkich raportów odtworzyło wynik. Nie dołączamy poprzednich prób ani nie zwiększamy liczby par po zobaczeniu przedziału. Następny eksperyment powinien osobno zbadać koszt inicjalizacji sesji oraz wpływ częstotliwości próbkowania pamięci na opóźnienie. Seria 330 trójek pozostaje wstrzymana.

| Plik próby kontrolnej | SHA-256 |
|---|---|
| `plan.json` | `ee03592220cbda3a9ac399970f2d6b4bc62196ede3a48b081190923c97f13632` |
| `result.json` | `065449e8922908dfe262bed8d7c45c9eb30c1c0a31e707bdb3d01bc91a855033` |

## Jak odtworzyć obliczenia

[Program pilotażu](../tools/qwen4/bench_smol_pilot.py) zapisuje obecnie plan v3. Przed startem system Windows przydziela proces uruchamiający do [obiektu zadania](../tools/qwen4/smol_worker.py). Nadzorca sprawdza PID, rodzica, przynależność do zadania i czas utworzenia interpretera. Po przekroczeniu limitu czasu kończy całe drzewo procesów. Odcisk środowiska obejmuje dodatkowe źródła, NumPy i ONNX. Liczniki CPU muszą poprzedzać uruchomienie procesu, a pierwsza dodatnia próbka pamięci GPU musi wystąpić przed końcem pierwszego żądania.

Wszystkie dostępne pary raportu procesu i rekordu nadzorcy z poprawnym pochodzeniem sprawdzamy pod kątem różnic bitów przed oceną jakości pomiaru. Kod 1 oznacza potwierdzoną niezgodność, 2 oznacza niekompletny pomiar lub awarię procesu bez potwierdzonej różnicy. Kod 0 informuje o zakończeniu pomiarów. Samotny plik procesu bez potwierdzenia nadzorcy nie wystarcza do stwierdzenia zgodności ani niezgodności.

Pierwszy test v3 na sprzęcie zakończył się kodem 2. W kontrolnym procesie A dwa następujące po sobie odczyty liczników bezczynności i czasu jądra Windows cofnęły się o 1 875 000 jednostek każdy. Zachowaliśmy przerwaną próbę. Używamy teraz jednej próbki CPU jako końca kontroli i początku obserwacji procesu, a kolejność sprawdzamy zegarem monotonicznym. Ponowny test na Intel Arc objął trzy procesy i 21 zgodnych generacji. Największy odstęp między próbkami GPU wyniósł 40,63 ms. Odtworzenie z surowych danych dało ten sam raport. SHA-256 planu to `bc589c4b856b8bc13c0315f7fcd1611fd516da043efb8c9f2ff13ad068856265`, a raportu `34b0b3c9f85770e135e537945b8002afedd691c994d6a879082569a57e920ae3`.

Wersja v2 miała węższy odcisk środowiska. Jej odtworzenie wymaga **obu** wcześniej zachowanych skrótów. Poza kodem samego programu pilotażu starsze odciski muszą odpowiadać bieżącym. Wynik obliczony od nowa z surowych danych musi zgadzać się z całym przypiętym raportem. Ten tryb nie uzupełnia historycznych danych o brakujące wersje pakietów lub czas utworzenia procesu. Do nowych pomiarów v3 pomiń parametr `--archived-result-sha256` i użyj skrótu nowego planu.

Poniższy przykład zakłada lokalne archiwum pilotażu oraz oryginalne środowisko Pythona z DirectML i tokenizers. Każdy nowy raport wymaga wolnej nazwy pliku.

```powershell
$pilot = 'E:/AIM/results/dev6/dx66-pilot32-quiet'
$plan = '8fccb6709c752309148d975418a25a31fe2c4d12d451d5a356660652f219c3c9'
$result = 'b33f508d6c1c1f64e21dcb20d7e2c9c2f4811d2600dd429440c50591252c14d4'
$opts = @('--directory', $pilot, '--plan-sha256', $plan, '--archived-result-sha256', $result)
python tools/qwen4/bench_smol_pilot.py --directory $pilot --review $plan --archived-result-sha256 $result
python tools/qwen4/audit_smol_method.py @opts --output method.json
python tools/qwen4/audit_smol_sampling.py @opts --output sampling.json
```

W [audycie metody](../tools/qwen4/audit_smol_method.py) tylko część `observed` opisuje pomiary. Sekcja `proposed_order` zawiera proponowaną kolejność. Sekcje `synthetic`, `synthetic_series` i `counterexamples` służą do kontroli działania reguł. W sztucznej serii 330 trójek dwie opóźnione generacje w pozycjach 5 i 7, liczonych od zera, trafiają do sąsiednich paczek. Wykrycie tej pary blokuje dodatnią ocenę. Wariant `conditional_packs` nie spełniał warunku już bez tej pary.
