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

## Gdzie zatrzymaliśmy próby

- **Rozpoznawanie bloków.** Na siedmiu nowych grafach narzędzie rozpoznało 24 z 30 poszukiwanych typów bloków. W modelu BLOOM wykryło tylko 2 z 5, poniżej wymaganego minimum 60% na graf.
- **Zmiana odpowiedzi modelu.** Wersja z warunkiem zmieniła mniej odpowiedzi na pytania niezwiązane z poprawką, ale nadal reagowała na podobne pytania, które wymagały innej odpowiedzi. Samo trafienie w wybrane pytanie nie wystarcza do wykazania, że model przyswoił fakt.
- **Wybór bloków do dokładniejszego zapisu.** Dwa procesy dały różne wyniki dla pierwszej trójki tekstów. Zatrzymaliśmy próbę przed końcową oceną. Nie wiemy jeszcze, czy tańsza metoda wyboru dorównuje pełnemu przeglądowi.

## Co proponujemy dalej

Prowadzimy dwa rodzaje badań. Przy odkrywaniu reguły pytamy, czy umiemy przewidzieć skutki zmiany w modelu. Przy kompresji mierzymy rozmiar, jakość odpowiedzi i czas wykonania. Połączenie metod ma sens, gdy każda z osobna wykaże korzyść.

1. **Sprawdzić zapis wag.** Porównać siedem sposobów odtworzenia wag Qwen3-0.6B i SmolLM2-360M. Nawet duży spadek błędu odtworzenia wag nie dowodzi poprawy odpowiedzi. Do tego potrzebna jest osobna próba na tekstach.
2. **Wyjaśnić problem z powtarzalnością.** Na sztucznych danych porównamy pierwsze i kolejne wywołania w świeżych procesach. Jeśli różnica się powtórzy, poszukamy pierwszej rozbieżnej warstwy. Limit prób ustalimy z góry.
3. **Sprawdzić reguły na większym modelu.** W osobnej próbie, po sprawdzeniu powtarzalności na sztucznych danych, zbadać w SmolLM2-360M 480 głowic i pięć reguł, czyli 2400 par. Wybrać najwyżej jedną parę. Najpierw sprawdzić, czy zastąpienie wyjścia głowicy średnią pogarsza przewidywania. Potem wymagać, by reguła odzyskała co najmniej 80% tej straty i pokonała prostsze zamienniki. Jeśli zabraknie kandydata lub precyzji pomiaru, nie otwierać zbioru 432 tekstów do oceny końcowej. Jedna potwierdzona para nie wystarcza do uogólnienia wyniku na inne głowice.
4. **Sprawdzić przydatność debuggera.** Przed zmianą w modelu zapisać przewidywanie, które odpowiedzi się zmienią. Sprawdzić, czy trafiamy częściej, niż gdybyśmy zawsze zakładali brak zmiany. Uwzględnić podobne pytania, na które odpowiedź powinna pozostać taka sama.
5. **Wypróbować `if` w sieciach `net`.** Sprawdzić obie gałęzie i wybór między nimi. Weryfikator powinien wykryć zmianę wagi używanej wyłącznie w `else`, nawet gdy dane testowe kierują wykonanie do pierwszej gałęzi. Osobno zmierzyć, ile pracy faktycznie udało się pominąć.
6. **Po próbie z uwagą zbadać [warstwy FFN](docs/podprzestrzenie-25.md).** Wybrać jedną warstwę i jedno zachowanie. Sprawdzić, czy funkcja może przejąć pracę małej grupy neuronów. Na nowych tekstach porównać efekt z usunięciem grupy, zastąpieniem jej średnią, obcą regułą oraz zmianami w losowych grupach o podobnej wielkości i aktywności.
7. **Porównać wykonanie na laptopie.** Najpierw uruchomić tę samą wersję po obu stronach porównania, żeby oszacować wahania pomiaru. Ustalić wspólny limit bajtów na cały pakiet, wliczając nagłówki, skale, słownik i parametry normalizacji. Porównać jakość, szczyt pamięci, czas rozpakowania, czas do pierwszego tokenu oraz szybkość generowania.

Na tym samym sprzęcie chcemy zachować **co najmniej 99% szybkości oryginału** w tokenach na sekundę. Dopuszczamy spadek o najwyżej 1%. Jeśli przedział niepewności obejmuje wyniki po obu stronach progu, zostawiamy sprawę nierozstrzygniętą. Osobno sprawdzamy zgodność bitową w trybach bezstratnych i jakość odpowiedzi przy zmianie precyzji.

Domyślną ścieżką pozostaje ONNX. Obsługę kolejnych CPU, GPU i NPU trzeba potwierdzić pomiarami na każdym urządzeniu.
