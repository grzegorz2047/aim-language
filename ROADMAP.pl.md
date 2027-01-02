# AIM · Nieformalna mapa rozwoju

[English](ROADMAP.md) · **Polski** · [Wprowadzenie do AIM](README.pl.md)

**Chcemy, żeby wytrenowany model dało się czytać i zmieniać jak program.** Wyobraź sobie, że otwierasz model, znajdujesz fragment odpowiedzialny za konkretne zachowanie i zastępujesz go kilkoma wierszami kodu. Docelowo AIM pokaże, które odpowiedzi się zmieniły, ile pamięci odzyskujesz i jak szybko działa całość.

To kierunek prac i propozycje doświadczeń. Kolejność może się zmienić wraz z wynikami. Nie ustalamy tu terminów wydań.

## Od grafu do funkcji

W [AIM 26.0](docs/aim-26.md) można już przejść część tej drogi.

1. [Otwórz obsługiwany model ONNX](docs/onnx-net-23.md) przez `aim convert`. Dostajesz kod sieci i wagi. Te ostatnie AIM może zapisać osobno w pliku `.safetensors`. Opcja `--strict` wymaga zapisania wszystkich operacji w kodzie AIM.
2. [Znajdź powtarzające się obliczenia](docs/funkcje-aimonnx-25.md). Funkcję można zapisać raz, importować z innego pliku i wywołać z różnymi wagami, także w `net multi`. Krótszy kod sam w sobie nie zmniejsza rozmiaru wag.
3. Zbuduj model przez `aim build` i porównaj go z oryginałem przez `aim verify`. Wynik mówi, co stało się na sprawdzonych wejściach. Dowód zgodności dla wszystkich wejść wymaga osobnego uzasadnienia.

Następny krok to ustalenie, **co robią wyuczone wagi**. Chcemy łączyć w jednym programie AIM czytelne funkcje, warunki i te obliczenia, do których nadal potrzebujemy wag. [Mały przykład z dwiema głowicami](examples/net/uwaga/uwaga.aim) pokazuje taki podział na losowych wagach.

## Jak może wyglądać odkryta reguła

W osobnym eksperymencie uruchomiliśmy wszystkie 30 warstw SmolLM2-135M-Instruct w jednym programie AIM z prawdziwymi wagami i funkcjami. Jedna z reguł przybliżała rozkład uwagi głowicy 8 w warstwie 6. Numery liczymy od zera.

Dla tekstu „Kot wrócił do domu” przy ostatnim tokenie reguła łączy trzy wektory. Tabela pokazuje ich przybliżony udział.

| Składnik | Udział |
|---|---:|
| Wartość dla bieżącego tokenu | 22,54% |
| Wartość dla pierwszego tokenu tekstu | 24,64% |
| Średnia wartości od początku do bieżącego tokenu włącznie | 52,82% |

Wagi nadal wyliczają wartości dla tokenów i przekształcają wynik głowicy. Reguła decyduje, jak połączyć wartości. Działa na tokenach, więc jedno słowo może zajmować kilka pozycji.

W Pythonie oceniliśmy cztery reguły na 160 nowych artykułach i 40 rozmowach. Tylko ta jedna w obu zbiorach pokonała wszystkie trzy proste zamienniki – wyzerowanie głowicy, średni wzór uwagi i regułę innej głowicy. Oryginał nadal trafniej przewidywał kolejny token. Na artykułach zamiana zwiększyła błąd przewidywania (NLL) o 0,002844 nata na token. Im niższy NLL, tym lepiej.

**Co z tego wynika dla kompresji?** W odrębnej próbie z 27 zamianami można było usunąć około 0,74% bajtów wyuczonych parametrów. Nie udało się przy tym utrzymać wzrostu NLL w granicy 0,03 nata na token. Nawet przydatna reguła może dać niewielką oszczędność.

## Trzy podejścia do kompresji

| Kierunek | Co już sprawdziliśmy | Co pozostaje do wykazania |
|---|---|---|
| Odwracalny zapis wag i obliczenia na spakowanych danych | [SmolLM2-135M na Intel Arc 130V](docs/smol-sycl.md) uzyskał zgodność bitową z ONNX DirectML w 109 ze 109 przypadków. W osobnej próbie zwykłe `generate` osiągnęło 600,02 MiB szczytu pamięci procesu. | Ile pamięci zajmuje całe wykonanie, łącznie z GPU, oraz czy wynik przenosi się na inne urządzenia i modele. |
| Różna precyzja w różnych częściach sieci | W eksperymencie z Qwen3-0.6B przy równym rozmiarze pakietu dobór precyzji według wpływu na przewidywania pokonał dobór według błędu samych wag na 43 z 48 tekstów. Wobec INT4 G256 o podobnym rozmiarze wygrał na 26 tekstach, a wobec INT4 z dopasowaniem skali na 27. Oryginał był lepszy na wszystkich 48. | Czy da się taniej wybierać części wymagające większej precyzji i zachować jakość odpowiedzi. |
| Funkcje zamiast wybranych obliczeń | Próba z uwagą pokazała, że można zrozumiale opisać część zachowania głowicy. | Czy po fizycznym usunięciu wag i doliczeniu kosztu funkcji zyskamy pamięć oraz czas. |

Przy podobnej wielkości pliku warto też porównać różne modele. W [próbie Qwen2.5 z plikami GGUF](docs/qwen2-iq32.md) po około 8 GB model 14B IQ4_XS zaliczył 8 z 24 zadań, a 32B IQ1_M zaliczył 3. Różnica w zadaniach nie rozstrzygnęła porównania statystycznie. W przewidywaniu tekstu 14B wygrał we wszystkich ośmiu oknach. Z tej pary najpierw sprawdzilibyśmy na laptopie 14B.

## Gdzie jesteśmy

Stan na 2 stycznia 2027. Ta część powstała po to, żeby pracę dało się ciągnąć dalej, gdy zabraknie którejś z osób albo któregoś z modeli AI. Aktualizujcie ją razem z pracą.

**Sam AIM.** Ostatnie wydanie to 26.0. Przy commicie `4009415` gałąź `main` ma od tego czasu 103 nowe commity. Poniższe rzeczy są już scalone, ale nie ma ich jeszcze w żadnym wydaniu:

- `if` w programach `net`, razem z `aim verify --require-branches`, które wykrywa gałąź pominiętą przez dane testowe
- kilka wyjść w zwykłym `net` oraz funkcje wywołujące inne funkcje
- `--dim`, czyli ustalenie swobodnej długości wejścia przy konwersji i sprawdzaniu modelu ONNX
- `--max-weights` i `--max-steps` oraz mniejsze zużycie pamięci w `aim build`
- uruchamianie plików GGUF z Qwen2, wektory int8 i [polskie demo głosowe](https://grzegorz2047.github.io/aim-language/duplex26.html), którego próby z prawdziwym mikrofonem nie mamy w zapisach

**Badania skończone i trwające:**

| Temat | Co wiemy | Gdzie to jest |
|---|---|---|
| Debugger sieci | Działający prototyp dla SmolLM2-135M: mapa części, zmiany, drogi sygnału i porównanie A/B. Szukanie części zapasowych nadal wybiera czasem mylące punkty startu. | gałęzie [`claude/network-debugger`][dbg] i [`claude/debugger-zapas`][dbgz] (nowsza, zawiera pierwszą) |
| Jak mały model kopiuje powtórzony tekst | Jedna postać czytelnej reguły spełniła wszystkie ustalone z góry warunki trzeciej rundy w SmolLM2-135M i LFM3-1.7B, także na zwykłym tekście. Każda głowica „co było potem” potrzebuje trzech własnych liczb. Próba całego obwodu w SmolLM2 nadal nie spełnia jednego warunku (K3), o 0,02 punktu procentowego. W Nanbeige4.3-3B jedna wspólna reguła zastępuje razem 80 części na powtórzonych losowych słowach, ale osobno pasuje tylko do 1 z 80 i zawodzi na zwykłym tekście. | gałąź [`claude/puzzle-plan`][puzzle], `research/puzzle/WYNIKI-*.md` |
| Czemu początek tekstu potrafi zepsuć kopiowanie | Dwa neurony z warstwy 2 (90 i 430) reagują na to, co dwie głowice tej warstwy dopisują do dalszych słów, po części z powodu pierwszego tokenu. Gdy zatrzymać te neurony, szkoda na losowych słowach średnio znika. Równie długie zmiany w 16 innych kierunkach szkodzą jeszcze mocniej, więc nie pokazaliśmy, że ten kierunek jest wyjątkowy. | archiwum, `zagadka` do `zagadka-5` |
| Droga przez warstwy 15, 16 i 17 | Czy głowice 6–8 z warstwy 15 sterują przez zapytania głowicą 0 z warstwy 17? Zastąpienie ich średnią zmieniło jej zapis o 2,06% zmienności, poniżej ustalonego progu 5%, więc nie. Nie mówi to nic o odpowiedziach modelu. | archiwum, `obwod` |
| Krótszy zapis wartości uwagi | Na 48 nowych tekstach kontrola przyjęła 715 z 768 odczytów i ani razu nie przyjęła błędnego. Przewidywaliśmy 768. W sztucznym teście na jednym rdzeniu odczyt był około dziesięciu razy wolniejszy. Szybkości generowania nie mierzono. | tylko lokalnie, `codex/aim-debugger-grupy-pozycji` i katalog wyników `aim-debugger-nowe-3321` |
| Reguły dla małych grup neuronów FFN | Detektor wydał 15 trafnych werdyktów na 15 w ślepym teście na wybranych sztucznych sieciach. Przeglądy pakietu dla prawdziwych modeli zostawiły 53 potwierdzone uwagi, a część się powtarza. Jedna z nich: dopasowanie energii w kontrolach nic nie zmienia. | [PR 34][pr34], uwagi w archiwum, `pr34/UWAGI.md` |
| Modele na samych liczbach całkowitych (D1) | SmolLM2-135M dał te same bity w systemach Windows, Linux i macOS oraz w przeglądarce. Warianty 4-bitowe tracą 0,13–0,18 nata na token. To nie jest część AIM. | [zgłoszenia 21][i21] i [22][i22], kod w prywatnym repozytorium laboratoryjnym |
| Spakowane wagi 4-bitowe | Te same bity co w rozpakowanej wersji 4-bitowej tego samego modelu, a nie w oryginale. Szczyt pamięci procesu spadł o 28% w SmolLM2-360M i o 21% w Qwen3-0.6B. Próba szybkości nie dała rozstrzygnięcia. Pomiar wykonał osobny program w C i Pythonie, a nie AIM. | skrypty kontrolne w archiwum, `m4*`; pomiary tylko na dysku właściciela i w prywatnym repozytorium laboratoryjnym |
| TinyASR, polska mowa | Cechy dźwięku i pierwsza z 15 warstw kodera działają w AIM z identycznymi bitami. Sprawdziliśmy to na sekundzie sztucznego dźwięku. Osobne badanie pokazuje, jak model opisuje podobne słowa. | gałęzie [`claude/tinyasr-wglad`][asr] i, dla badania słów, [`claude/tinyasr-slowa`][asrs] |
| Rozpoznawanie powtarzających się bloków | Runda 3 znalazła 24 z 30 typów, ale w BLOOM tylko 2 z 5, poniżej progu 60% na graf. | gałąź [`claude/multi-blocks-r3`][blocks] |

**Archiwum** to gałąź [`claude/badania-2027-01`][arch], katalog `research/badania`, z planami, skryptami, wynikami i starszymi prototypami. Większość jest po polsku. Surowe wartości prób 2–5 są w [`claude/zagadki-surowe`][raw].

### Co istnieje tylko na jednym dysku

Tych gałęzi nie ma na GitHubie. O ich publikacji decyduje właściciel projektu.

| Gałąź lokalna | Commit | Zawartość |
|---|---|---|
| `codex/aim-debugger-grupy-pozycji` | `98079b7` | najnowszy debugger z zapisem uwagi, zawiera już `sygnal-3023`, `poprawki-3042` i całą gałąź `claude/debugger-zapas` |
| `codex/aim-debugger-trzy-pozycje` | `d8321be` | reguła trzech pozycji dla głowicy L16.H0 |
| `codex/aim-obwod-15-17` | `0e3db8a` | geometria i kontrprzykłady dla warstw 15–17 |
| `codex/aim-hybrid-smol135` | `982ae11` | prawdziwa warstwa uwagi w AIM oraz próba zamiany 27 głowic: cztery pojedyncze zamiany były lepsze od kontroli, a wszystkie 27 razem przekroczyły granicę błędu |

Tylko lokalnie jest też 74 starszych gałęzi roboczych `codex/aim-25.0-dev6.*` i `dev7.*` oraz katalog wyników z surowymi danymi i raportami, którego nie ma w gicie. Niektóre lokalne kopie nadal pokazują takie gałęzie pod `origin/`, więc sprawdzajcie na samym GitHubie.

Codex i Antigravity to dwa z agentów AI pracujących nad AIM. Antigravity ma też lokalnie kompilator całego bloku hybrydowego, którego nie ma w żadnym repozytorium. Streszczenia pozostałych raportów są w zgłoszeniu 2 prywatnego repozytorium laboratoryjnego. Dostęp do niego daje tylko właściciel projektu.

## Gdzie zatrzymaliśmy próby

Nie powtarzajcie ich bez nowego pomysłu.

- **Zmiana odpowiedzi modelu.** Wersja z warunkiem zmieniła mniej odpowiedzi na pytania niezwiązane z poprawką, ale nadal reagowała na podobne pytania, które wymagały innej odpowiedzi. Samo trafienie w wybrane pytanie nie wystarcza do wykazania, że model przyswoił fakt.
- **Wybór bloków do dokładniejszego zapisu.** Dwa procesy dały różne wyniki dla pierwszej trójki tekstów. Zatrzymaliśmy próbę przed końcową oceną. Nie wiemy jeszcze, czy tańsza metoda wyboru dorównuje pełnemu przeglądowi.
- **Usuwanie martwych neuronów FFN.** W SmolLM2-135M ich nie ma: 0 z 46 080.
- **Zastąpienie całej pierwszej warstwy FFN tabelą.** Nawet tabela dla pełnego słownika zachowała tylko około 60% najlepszych przewidywań.
- **Ochrona czterech głowic kopiowania przed grubym zaokrągleniem.** Nie uratowała kopiowania.
- **Podpowiadanie powtórzeń w modelu INT3.** Odzyskało tylko 3,5–6,7% straty.
- **Format do bezstratnych archiwów (`J`).** Dostrojona znana metoda dała mniejsze pliki we wszystkich trzech badanych modelach. Zobacz [zgłoszenie 8][i8].

## Co proponujemy dalej

Prowadzimy dwa rodzaje badań. Przy odkrywaniu reguły pytamy, czy umiemy przewidzieć skutki zmiany w modelu. Przy kompresji mierzymy rozmiar, jakość odpowiedzi i czas wykonania. Połączenie metod ma sens, gdy każda z osobna wykaże korzyść.

1. **Wprowadzić debugger do AIM.** Uzgodnić jedną wersję, przejść na tym samym commicie pełne testy i kontrole strony, a potem otworzyć PR. Pierwsza wersja może być mała.
2. **Pokazać jeden pełny przykład.** Wziąć mały model, znaleźć część, zmienić ją i udowodnić, co się zmieniło. Przed zmianą zapisać przewidywanie, które odpowiedzi się zmienią. Sprawdzić, czy trafiamy częściej, niż gdybyśmy zawsze zakładali brak zmiany, i uwzględnić podobne pytania, na które odpowiedź powinna pozostać taka sama.
3. **Przygotować wydanie.** Wszystko z listy na początku jest scalone, ale niewydane. `if` sprawdziliśmy na sztucznych sieciach. Nie zmierzyliśmy, ile pracy pomija prawdziwy model.
4. **Naprawić PR 34.** Usunąć usterki, dodać testy, które je wykrywają, i dołączyć aktualny `main`. Potem przeprowadzić drugi, trudniejszy ślepy test z osłabionymi regułami, który jeszcze nie powstał. Dopiero po nim badać [warstwy FFN](docs/podprzestrzenie-25.md) w prawdziwym modelu. Każdą regułę porównać z usunięciem grupy, jej średnią, obcą regułą oraz losowymi grupami o podobnej wielkości i aktywności.
5. **Sprawdzić, czy szkoda idzie przez uwagę.** Neurony 90 i 430 mocno reagują przy niektórych słowach, które nazywamy oznaczonymi. Plan szóstej próby zatrzymuje uwagę warstw 3–9 i sprawdza, czy szkoda znika. Programu jeszcze nie ma. Antigravity zgłosiło się, żeby go napisać i sprawdzić na sztucznych sieciach. Zobacz `zagadka-6/PLAN.md` w archiwum.
6. **Zapis uwagi.** Z 53 odmów 44 wynikły tylko z granicy błędu dla sumy trzech głowic, a przy 51 widoczne były już ponad trzy oznaczone słowa. W zapisie brakuje wartości potrzebnych do znalezienia głębszej przyczyny, więc wymaga to nowego biegu. Przed nim rozstrzygnąć, czy oszczędność jest warta wolniejszego odczytu: użyta w jednej grupie z 90 daje 0,33% pamięci na zapis uwagi. Każdy nowy wybór wymaga nowych tekstów.
7. **Przyjmować więcej sieci.** Najpierw kilka wejść, potem krótszy zapis, Slice, Split i Pad oraz normalizacja. Plany są w archiwum, `wielowej` i `braki`.
8. **Sprawdzić reguły na większym modelu.** W osobnej próbie, po sprawdzeniu powtarzalności na sztucznych danych, zbadać w SmolLM2-360M 480 głowic i pięć reguł, czyli 2400 par. Wybrać najwyżej jedną parę. Najpierw sprawdzić, czy zastąpienie wyjścia głowicy średnią pogarsza przewidywania. Potem wymagać, by reguła odzyskała co najmniej 80% tej straty i pokonała prostsze zamienniki. Jeśli zabraknie kandydata lub precyzji pomiaru, nie otwierać zbioru 432 tekstów do oceny końcowej. Jedna potwierdzona para nie wystarcza do uogólnienia wyniku na inne głowice.
9. **Wyjaśnić problem z powtarzalnością.** Na sztucznych danych porównać pierwsze i kolejne wywołania w świeżych procesach. Jeśli różnica się powtórzy, poszukać pierwszej rozbieżnej warstwy. Limit prób ustalić z góry.
10. **Zapis wag.** Skala dobrana według błędu wag zmniejszyła ten błąd o 15% w Qwen3-0.6B i SmolLM2-360M. To nie dowodzi lepszych odpowiedzi. Próba na tekstach była zaplanowana, ale najpewniej zostałaby bez rozstrzygnięcia, więc jej odradzamy. Bardziej obiecująca jest tabela słów int8 z dokładną poprawką: w naszym próbnym formacie 4-bitowym pakiet zmalałby o 36% w Qwen3-0.6B i o 21% w SmolLM2-360M przy tych samych bitach. Pamięci procesu nie mierzono.
11. **Porównać wykonanie na laptopie.** Najpierw uruchomić tę samą wersję po obu stronach porównania, żeby oszacować wahania pomiaru. Ustalić wspólny limit bajtów na cały pakiet, wliczając nagłówki, skale, słownik i parametry normalizacji. Porównać jakość, szczyt pamięci, czas rozpakowania, czas do pierwszego tokenu oraz szybkość generowania.

### Pytania do wzięcia

2 stycznia 2027 właściciel projektu poprosił, żeby resztę badań mógł podjąć dowolny model. Każde zaczyna się od planu z progami i wnioskami zapisanymi z góry. Bieg na prawdziwym modelu nadal wymaga zgody właściciela.

- Czemu 16 innych zmian tej samej długości szkodzi kopiowaniu mocniej niż zmiana neuronów 90 i 430?
- Głowica L16.H0 traci przy tej parze większość kopiowania, a przy innych zmianach niewiele. Czy to osobna droga szkody? Zauważyliśmy to dopiero po próbie.
- Czy taka sama szkoda występuje w zwykłym tekście? Wszystkie pięć prób użyło losowych słów.
- Czemu pierwszy token pomaga kopiowaniu, gdy zabrać mu jego własny sygnał?
- Co robi L11.MLP? Czwarta próba tego nie rozstrzygnęła.
- Głowice L15.H7 i L15.H8 zapisują dla L17.H0 niemal przeciwne zmiany. Czy te zmiany się znoszą?
- Czy L29.MLP naprawia każdą słabą odpowiedź, czy tylko brak określonych części?
- Jak szukanie zapasu ma wybierać części na start? To da się sprawdzić na sztucznych sieciach.

### Co czeka na właściciela projektu

- czy opublikować wymienione wyżej gałęzie lokalne
- czy zacząć poprawki w PR 34
- który commit zamrozić jako następne wydanie
- czy uruchomić szóstą próbę, gdy program będzie gotowy
- czy uczyć od zera małą sieć, dla której jest tylko plan, na lokalnym dysku
- czy uruchomić przygotowaną próbę kopiowania na K2 Horizon 3.7B. Przewidywanie jest zamrożone, a program napisany, ale model trzeba pobrać

### Zasady, których się trzymamy

- Pytania, progi i brzmienie wniosków zapisujemy **przed** pomiarem. Nie powtarzamy biegu dlatego, że wynik rozczarował.
- „Nierozstrzygnięte” to też wynik. Podajemy go.
- Program sprawdzamy na sztucznych sieciach ze znaną odpowiedzią, zanim dotknie prawdziwego modelu.
- Biegi na prawdziwych modelach, scalenia i wydania wymagają zgody właściciela projektu. Jeden model AI nie może przekazać tej zgody drugiemu.
- Główne liczby przelicza ktoś inny niż autor.

Na tym samym sprzęcie chcemy zachować **co najmniej 99% szybkości oryginału** w tokenach na sekundę. Dopuszczamy spadek o najwyżej 1%. Jeśli przedział niepewności obejmuje wyniki po obu stronach progu, zostawiamy sprawę nierozstrzygniętą. Osobno sprawdzamy zgodność bitową w trybach bezstratnych i jakość odpowiedzi przy zmianie precyzji.

Domyślną ścieżką pozostaje ONNX. Obsługę kolejnych CPU, GPU i NPU trzeba potwierdzić pomiarami na każdym urządzeniu.

[dbg]: https://github.com/grzegorz2047/aim-language/tree/claude/network-debugger/research/debugger
[dbgz]: https://github.com/grzegorz2047/aim-language/tree/claude/debugger-zapas/research/debugger
[puzzle]: https://github.com/grzegorz2047/aim-language/tree/claude/puzzle-plan/research/puzzle
[asr]: https://github.com/grzegorz2047/aim-language/tree/claude/tinyasr-wglad/research/tinyasr
[asrs]: https://github.com/grzegorz2047/aim-language/tree/claude/tinyasr-slowa/research/tinyasr-slowa
[blocks]: https://github.com/grzegorz2047/aim-language/tree/claude/multi-blocks-r3
[arch]: https://github.com/grzegorz2047/aim-language/tree/claude/badania-2027-01/research/badania
[raw]: https://github.com/grzegorz2047/aim-language/tree/claude/zagadki-surowe/research/zagadki-surowe
[pr34]: https://github.com/grzegorz2047/aim-language/pull/34
[i8]: https://github.com/grzegorz2047/aim-language/issues/8
[i21]: https://github.com/grzegorz2047/aim-language/issues/21
[i22]: https://github.com/grzegorz2047/aim-language/issues/22
