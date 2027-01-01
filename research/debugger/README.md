# Debugger sieci

Prototyp do zaglądania w SmolLM2-135M-Instruct: przejście warstwa po warstwie, zatrzymania, podgląd, zmiany i droga od odpowiedzi do części, które ją dały. Działa lokalnie, na samym procesorze.

## Start

```bash
pip install -r research/debugger/requirements.txt
```

```bash
python research/debugger
```

Drugie polecenie otwiera stronę w przeglądarce, domyślnie na porcie 8791. Gdy jest zajęty, program bierze inny wolny. Za pierwszym razem pobiera model (około 270 MB) do pamięci podręcznej i sprawdza sumy SHA-256. Potem sieć nie jest potrzebna. Własny katalog z modelem wskazuje `--model KATALOG`.

Bez pobierania można obejrzeć małą sieć, w której odpowiedź jest z góry znana: `python research/debugger --siec mala`.

![Mapa odpowiedzi po każdej warstwie i porównanie po zmianie](screens/1-mapa-i-zmiana.png)

Pozostałe zrzuty: [ślad](screens/2-slad.png), [wybrana część](screens/3-czesc.png), [telefon: mapa](screens/4-telefon-mapa.png), [telefon: ślad](screens/5-telefon-slad.png).

## Co pokazuje który widok

Nazwy części: `L23.H4` to głowica 4 w warstwie 23, `L10.N17` to neuron, `L24.MLP` to cały blok MLP. Warstwy, głowice i słowa liczymy od zera. „Słowo” to token, czyli czasem tylko kawałek słowa.

| Widok | Co widać | Polecenie |
|---|---|---|
| Mapa i krok | co sieć odpowiedziałaby po każdej warstwie, przy każdym słowie | `krok "zdanie"` |
| Zatrzymania | bieg do warunku, np. `L23.H4[:3]>0.5` (głowica patrzy na słowo 3) albo `odpowiedz=␣Paris` | `krok "zdanie" --stop …` |
| Podgląd | odpowiedź, uwaga, najsilniejsze neurony i liczby stanu w wybranym miejscu | na stronie |
| Przed zmianą i po niej | wyłączenie, osłabienie, ustawienie wartości, przecięcie połączenia, wynik z innego zdania (całej części albo jednego połączenia) | `porownaj "zdanie" --zmiana L23.H4=off` |
| Skąd ta odpowiedź | wkład każdej części w logit, dowolnie głęboko; obok próba wyłączenia | `slad "zdanie" --droga L23.H4:4` |
| Mapa przyczyn | skutek wyłączenia każdej głowicy i każdego MLP, potem par | `mapa "zdanie"` |
| Porównanie A/B | gdzie dwa przebiegi się rozchodzą i przez którą część | `ab "zdanie" --b-zmiana L16.H0=off` |
| Drogi sygnału | którędy zmiana głowic jednej warstwy dociera do głowicy dalszej warstwy | `drogi "zdanie" --zrodla L15.H6 --czytajaca L17.H0` |
| Wybrana część | same wagi: jakie słowa czyta i zapisuje, czy kopiuje, partnerzy, powtórki | `wagi L23.H4` |
| Kod AIM | dokładny program albo czytelny szkic, uruchomione obok sieci | `kod L23.H4 "zdanie"` |
| Znaleziska | wpisy z `findings.json` przy częściach, klikalne | `--znaleziska PLIK` przed poleceniem |

Przed każdym poleceniem stoi `python research/debugger`. Wszystkie rodzaje zmian wypisuje `python research/debugger porownaj --help`, a na stronie „Jak to zapisać?”.

Oznaczenia rozdzielają rodzaje wiedzy:

- **✓ przyczyna, sprawdzona zmianą**: część została zmieniona i odpowiedź się zmieniła, na tym zdaniu.
- **Σ rachunek**: wkłady sumują się do prawdziwego logitu, a reszta jest pokazana. To podział wyniku, jeszcze nie przyczyna.
- **≈ podobieństwo wag**: nigdy samo nie dowodzi, co część robi.

W śladzie „potwierdzone” znaczy, że szansa słowa zmieniła się w przewidzianą stronę o co najmniej 10% swojej wartości. „Przeciwnie” to taka sama zmiana w drugą stronę, a „bez wpływu” mniejsza. Próg 10% to umowa.

## Wstrzykiwanie mechanizmów

[Osobny pokaz](wstrzykiwanie/README.md): prawdziwa warstwa SmolLM2 zapisana w AIM dostaje pętlę, czytelną regułę w jednej głowicy, wcześniejsze wyjście albo poprawkę z warunkiem. Ta ostatnia liczy dobrze, ale nie spełniła kryteriów zapisanych przed pomiarem. Wyuczone wagi zostają te same. Zmienia się kod AIM, w krokach 2 i 4 dochodzi też mały zestaw podanych liczb, a przy wcześniejszym wyjściu następne programy pomija skrypt w Pythonie.

## Przykład: od odpowiedzi do przyczyny

Zdanie „The capital of France is”. Sieć odpowiada „␣Paris” z szansą 46,9%. Logit 15,965487 to suma części 15,965489 i reszta −0,0000026.

1. **Największy wkład wśród głowic ma L23.H4: +2,82.** Po jej wyłączeniu przy ostatnim słowie szansa spada do 24,5%, a odpowiedzią staje się „␣the”. **Potwierdzone.**
2. **Głowica patrzy na „France” z uwagą 0,93**, skąd bierze +2,81 z tych 2,82. Bez tego jednego spojrzenia szansa wynosi 24,7%. **Potwierdzone.**
3. **To, co tam czyta, pochodzi według rachunku głównie z L0.MLP: +1,85.** Po przecięciu tego połączenia szansa wynosi 42,6%. **Obalone:** tę samą informację głowica dostaje też innymi drogami.
4. **Wkład L0.MLP pochodzi prawie cały z samego słowa „France”** (+1,82 z 1,85).

Próba zamiany: wynik samej L23.H4 wzięty ze zdania „The capital of Poland is” obniża „␣Paris” do 0,4%, a „␣Warsaw” rośnie od zera do 12,7%. Głowica przenosi więc informację o kraju. To jeszcze nie znaczy, że sama zna stolice. W zdaniu o Polsce sieć i tak odpowiada „␣the”, a wyłączenie L23.H4 nie obniża tam „␣Warsaw”.

**Ślad nie pokazał wszystkiego.** L12.H0 ma wkład zaledwie −0,30, a jej wyłączenie obniża „␣Paris” do 15,2%, mocniej niż wyłączenie L23.H4. Działa pośrednio, przez późniejsze części. Z dziesięciu głowic o największym wkładzie próba potwierdziła tu jedną, a w zdaniu o rowerach cztery ([pomiar](checks/base_rate.json)). Wkład traktuj więc jako wskazówkę, co sprawdzić.

## Mapa przyczyn

Ślad mówi, ile część **dopisała** do odpowiedzi. Mapa mówi, co się **stanie, gdy jej zabraknie**. To dwie różne rzeczy, więc mapa pokazuje je obok siebie.

Program wyłącza po kolei każdą z 270 głowic i każdy z 30 bloków MLP. Za każdym razem mierzy, o ile gorzej sieć przewiduje właściwe słowo. Potem bierze 12 części o największym skutku i wyłącza je parami, czyli 66 razy.

![Mapa przyczyn dla jednego zdania](screens/6-mapa-przyczyn.png)

| Kolumna | Znaczenie |
|---|---|
| **skutek** | wzrost błędu w natach po wyłączeniu. 0,1 to szansa mniejsza o około 10%, a 0,7 o połowę. Ujemny: część przeszkadzała. |
| **wkład** | rachunek ze śladu, w sieci bez zmian, ponad średnią wszystkich słów |
| **duży wkład, mały skutek** | część dużo dopisuje, ale bez niej sieć radzi sobie podobnie |
| **mały wkład, duży skutek** | część sama prawie nic nie dopisuje, ale inne na niej polegają |
| **dodatek** (pary) | skutek pary minus oba skutki osobno. Dodatni sugeruje zapas, ujemny wspólną drogę. |

„Duży” znaczy od 0,2, a „mały” poniżej 0,2 i co najmniej 3 razy mniej. To umowa.

```bash
python research/debugger mapa "The capital of France is" --zapisz mapa.json
```

```bash
python research/debugger mapa --powtorz mapa.json
```

Przydatne dodatki:

- `--plik zdania.txt` albo `--ciagi 32`: wiele zdań albo losowe ciągi z powtórką. Mapa podaje wtedy średnią i rozrzut.
- `--wylaczanie srednia`: wstaw średni wynik części zamiast zera. Mapa zawsze pisze, co wybrano.
- `--stale L16.H0`: części wyłączone przez cały czas.
- `--zestaw L17.H3+L18.H6`: własna para lub większy zestaw.

Przycisk „Przerwij” albo Ctrl+C kończy liczenie i pokazuje to, co już zmierzono. Reszta ma napis „nie zmierzono”, nigdy zero. Zapis zawiera zdania, ustawienia, sumy plików modelu i wersję kodu.

**Jak ostrożnie to czytać:**

- Mapa dotyczy tylko podanych tekstów i wybranego sposobu wyłączania. Zero i średnia dają inne kolejności.
- Dodatni dodatek nie dowodzi zapasu. Błąd w natach rośnie szybciej, gdy sieć już się myli, więc dodatek wychodzi też u części, które na siebie nie reagują.
- Ujemny dodatek wychodzi również wtedy, gdy jedna część psuje już prawie wszystko.
- Mapa par obejmuje tylko 12 najsilniejszych części. Zapas, którego brak sam nie szkodzi, do nich nie trafi. Do tego służą polecenie `zapas` oraz `--stale` i `--zestaw`.

### Co pokazała na znanym mechanizmie

Na 32 ciągach losowych słów z powtórką porównaliśmy mapę z czterema głowicami, które wcześniej uznano za obwód kopiujący ([liczby](checks/causes.json)). Miejsce wśród 270 głowic, według skutku:

| Głowica | wyłączenie średnią | wyłączenie zerem |
|---|---|---|
| 16/0 | **1** | **2** |
| 18/6 | **2** | **5** |
| 18/7 | **5** | 26 |
| 17/3 | 82 | 39 |

- **Trzy z czterech głowic są na czele mapy liczonej średnią.** 17/3 mapa przeoczyła: wyłączona sama prawie nie szkodzi.
- **Zero i średnia dają różne mapy.** Zero może wypychać sieć w stan, którego zwykle nie widzi. W sieciach losowych, w których nic nie ma, na 32 ciągach typowy skutek przy zerze to aż 0,74 nata, a przy średniej 0,24. Na wielu ciągach lepiej więc wybrać średnią.
- **Mapa wskazuje, co sprawdzić, a niczego nie rozstrzyga.** Pomysły o głowicach zapasowych i równoległych sprawdzamy osobno, na nowych ciągach i według zasad zapisanych przed pomiarem: [18/8 i 17/8, wynik](checks/WYNIK-18-8.md) oraz [17/4 i 17/5, wynik](checks/WYNIK-17.md).

## Głowice zapasowe

Gdy dwie części się zastępują, wyłączenie jednej prawie nic nie zmienia, więc zwykła mapa ją pomija. To polecenie szuka takich części celowo:

```bash
python research/debugger zapas --plik zdania.txt --zapisz zapas.json
```

Na małej sieci z ukrytym zapasem można to zobaczyć od razu, bez pobierania modelu:

```bash
python research/debugger --siec zapasowa zapas --przyklady 16
```

1. Wyłącza osobno każdą część i patrzy, które inne zaczęły wtedy dopisywać do odpowiedzi więcej.
2. Dokłada tę, która wzrosła najbardziej, i patrzy znowu. Tak znajduje też zapas zapasu. Osobno sprawdza, razem i w parach, części, które dużo piszą, a których brak mało szkodzi.
3. Wyrzuca z zestawu części, których wyłączenie nie powiększa straty.
4. Mierzy zestaw na innych tekstach niż te, na których go znalazło. Podział jest losowy i zawsze taki sam, a kopie tekstu trafiają do jednej połowy. Potrzeba co najmniej 8 różnych tekstów, a lepiej 32 albo więcej.

| Napis | Co znaczy |
|---|---|
| **zapas czynny** | gdy reszty zestawu brakuje, któraś część dopisuje co najmniej o połowę więcej niż zwykle |
| **równoległe** | każda robi zawsze swoje, a reszta pokrywa co najmniej 75% straty |
| **rodzaj niepewny** | na jednej połowie tekstów wyszło jedno, a na drugiej drugie |
| **niepotwierdzony** | na drugiej połowie tekstów zapas był za słaby albo zbyt różny. Tak wygląda też zapas, który działa tylko w niektórych tekstach |
| **sama** | strata po wyłączeniu tylko tej części. Minus znaczy, że odpowiedź się poprawiła |
| **bez reszty** | strata po jej wyłączeniu, gdy pozostałe z zestawu już nie działają |
| **reszta pokrywa** | jaką część straty usuwają pozostałe. Ponad 100% znaczy to samo co minus przy „sama” |

Stratę mierzymy w przewadze właściwego słowa nad pozostałymi, a nie w natach. W natach dwie niezależne części też wyglądają jak zapas, gdy sieć jest bardzo pewna. Progi 50% (zapas czynny) i 75% (równoległe) to umowa.

Sam wzrost zapisu może być złudzeniem. Gdy po wyłączeniu części stan maleje, normalizacja wzmacnia wejście wszystkich dalszych części. Gdy stan rośnie, skala z sieci bez zmian wpuszcza go w całości i daje absurdalnie duże liczby. Gdy część psuje odpowiedź, ta sama skala robi z tego równie absurdalną liczbę ujemną. Dlatego w każdym miejscu liczymy zapis przy obu skalach i bierzemy ten bliższy zwykłemu. Gdy jedna skala pokazuje wzrost, a druga spadek, przyjmujemy brak zmiany. Kolumna „pisze bez reszty” też tak powstaje.

Wzrost nadal nie mówi, czy pomaga. Nazwa „zapas czynny” opisuje to, co część pisze wprost, a nie zysk z tej reakcji.

Kilka mocnych części, które nic o sobie nie wiedzą, też może wyjść jako równoległe. Jest tak, gdy brak jednej z nich naprawdę prawie nic nie kosztuje.

Dwie skale nie wykryją też wzmocnienia z drugiej ręki. Jeśli normalizacja wzmocniła wcześniejszą część, a ta pisze więcej do wejścia późniejszej, to późniejsza wyjdzie jako zapas czynny, choć nic nie wie o braku. Zestaw naprawdę pokrywa wtedy stratę, tylko nazwa sugeruje za dużo.

**Czego nie zobaczy:**

- Zapasu, który nie pisze wprost do odpowiedzi, tylko podaje coś dalszym częściom.
- Zapasu, który pokrywa mniej niż połowę straty.
- Części, która naprawdę pisze mniej niż o połowę więcej, jeśli zestaw pokrywa poniżej 75% straty.
- Czasem zapasu po częściach, których brak powiększa stan wiele razy. Skala z sieci bez zmian może wtedy ukryć prawdziwy wzrost. W sieciach próbnych działo się to od około 9 razy.
- Zapasu czynnego przy `--wylaczanie srednia`, jeśli budzi go brak jakiegoś znaku. Średnia nadal ten znak zawiera. W sieciach próbnych średnia nie znalazła żadnego takiego zapasu, a zero znalazło wszystkie.
- Zapasu równoległego spoza 8 części o największym wkładzie. Polecenie pisze wtedy, ile części pominęło.

Sprawdzone na małych sieciach z ukrytym zapasem. Na SmolLM2 był na razie jeden przebieg, jeszcze przed tą poprawką liczenia wzrostu, więc mógł zacząć od złych miejsc.

## Porównanie A/B

Dwa przebiegi miały być takie same albo prawie takie same, a nie są. Porównanie pokazuje, **gdzie się rozchodzą** i **która część za to odpowiada**.

![Porównanie oryginału z wagami INT4](screens/8-porownanie-ab.png)

Strona B może mieć:

- inne zmiany: `--b-zmiana L16.H0=off`,
- inne zdanie o tej samej liczbie tokenów: `--b-zdanie "…"`,
- inne wagi: `--b-wagi int4`, `--b-wagi int8` albo drugi katalog podany przez `--model-b KATALOG` przed poleceniem. `--czesci L3.uwaga,L4.MLP` zaokrągla tylko wybrane części.

```bash
python research/debugger ab "The capital of France is" --b-wagi int4 --zapisz ab.json
```

```bash
python research/debugger ab --powtorz ab.json
```

**Co widać po kolei:**

1. **Pierwsza różnica w ogóle i pierwsza znacząca.** Etap, słowo i wielkość względem stanu. Próg 10% to umowa i można go zmienić na stronie. Przy innych wagach pierwsza różnica jest prawie zawsze na samym początku, więc sama niewiele mówi.
2. **Tabela wzrostu.** Pusta komórka znaczy dokładnie zero.
3. **Pierwsze słowo z inną odpowiedzią** i warstwa, od której odpowiedzi różnią się już na stałe. Odczyt ze stanów pośrednich to rachunek, a nie przyczyna.
4. **Dwie listy części.** Lewa: w B jedna część jest wzięta z A. Prawa: w A jedna część jest wzięta z B. Liczba mówi, jaka część różnicy wtedy znika. Ujemna znaczy, że po zamianie jest dalej niż było.

Listy mogą się nie zgadzać. To nie błąd: znaczenie części zależy wtedy od reszty sieci.

**Przy innych wagach „część” znaczy wagi tej części**, a nie jej wynik z drugiego przebiegu. Wagi K i V są wspólne dla trzech głowic. Dlatego najmniejszą częścią jest tu cała uwaga warstwy albo blok MLP, każde ze swoją normalizacją. `emb` to tabela słów, używana na wejściu i na wyjściu.

**Reguła zaokrąglania.** Każdy wiersz macierzy dzielimy na grupy po 32 kolejne wagi. Krok grupy to jej największa wartość bezwzględna podzielona przez 7 (INT4) albo 127 (INT8). Waga staje się najbliższą całkowitą liczbą kroków. Normalizacje zostają bez zmian, a obliczenia dalej są w FP32. To prosta reguła do oglądania różnic, a nie odpowiednik żadnego gotowego schematu.

### Przykład: oryginał obok INT4

Sześć krótkich zdań, odpowiedź po ostatnim słowie ([liczby](checks/ab_smol.json)). **To przykład, a nie wniosek o modelu: zdań jest za mało.**

- **INT8** prawie nic nie zmienia. Średnia odległość odpowiedzi to 0,002 nata, a końcowa odpowiedź jest wszędzie taka sama.
- **INT4** daje odległość 0,88 nata (rozrzut 0,48). W trzech z sześciu zdań końcowa odpowiedź jest inna, np. „␣Paris” zmienia się w „␣the”.
- **Obie listy zaczynają się tak samo:** tabela słów (33% i 35%) i L29.MLP (19% i 21%).
- **Dalej się rozchodzą.** Uwaga warstwy 12 jest czwarta na lewej liście (10%), a na prawej jedenasta (6%).
- **Naprawienie jednej części może pogorszyć wynik.** Oryginalny L2.MLP w sieci INT4 średnio powiększa różnicę o 14%, choć pogarsza tylko trzy z sześciu zdań. Ujemnych jest 25 z 61 części.

### Ograniczenia

- Zamieniamy po jednej części. Udziały nie sumują się do 100%, a pary nie są sprawdzane.
- Strony mogą różnić się wagami albo zmianami i zdaniem, ale nie wszystkim naraz.
- Tabela wzrostu mierzy długość różnicy. Mała różnica w ważnym kierunku może znaczyć więcej niż duża w nieważnym.
- Drugi katalog modelu sprawdzono na małej sieci i na kopii tych samych wag, a nie na innym wytrenowanym modelu.

## Drogi sygnału

Zmieniamy wynik kilku głowic jednej warstwy i patrzymy na jedną głowicę dalszej warstwy. Pytanie brzmi: **którędy ta zmiana do niej dociera?** Zmiana stanu przed głowicą czytającą to suma: sama zmiana źródeł, zmiana MLP tej warstwy oraz zmiany głowic i MLP warstw pośrednich. Te składniki łączy się w grupy, najwyżej sześć.

```bash
python research/debugger drogi --plik zdania.txt --zrodla L15.H6,L15.H7,L15.H8 --czytajaca L17.H0 --wylaczanie srednia --srednia-plik inne.txt --kanal L16.uwaga --zapisz drogi.json
```

Głowica czytająca dostaje Q ze stanu, w którym zmieniły się tylko wybrane grupy. K i V zostają bez zmian. Dla każdego zdania zapisujemy:

| Liczba | Znaczenie |
|---|---|
| **D** | jak bardzo zmienia się zapis głowicy, gdy zmienią się wszystkie grupy |
| **S** | to samo, gdy zmieni się tylko jedna grupa |
| **E** | to samo, gdy zmienią się wszystkie grupy oprócz tej jednej, czyli ile zostaje bez niej |
| **N** | kwadrat odległości dwóch zapisów: ze wszystkimi grupami i ze wszystkimi bez tej jednej |
| **kierunek** (`cos`) | czy zmiana od jednej grupy idzie w tę samą stronę co cała |
| **pełna zmiana** (`pelna`) | gdy zmienią się Q, K i V |
| **iloczyny** (`iloczyn_S`, `iloczyn_ME`) | zmiana od jednej grupy razy cała zmiana oraz razy zmiana bez tej grupy |

**N nie mówi, czy zmiana maleje.** Może być większe od D. Przykład: jedna grupa ciągnie zapis w lewo, a reszta w prawo. Wtedy D jest małe, a N i E duże.

To kwadraty długości, średnia po słowach od numeru 2. Zdania krótsze niż 3 słowa program odrzuca i o tym pisze. Brak pomiaru to `null`, nigdy zero.

- `--wylaczanie` wybiera, co wstawić zamiast wyniku źródeł: `zero`, `srednia` z innych zdań, `dawca` (drugie zdanie tej samej długości) albo `stala` (podany wektor).
- `--grupa nazwa=L15.MLP+L16.uwaga` tworzy własne grupy. Każdy składnik musi być w dokładnie jednej.
- `--kanal L16.H3` liczy osobno zmianę tej głowicy przez V oraz przez Q i K. `L16.V1` to wszystkie głowice grupy V1. Pierwszy wiersz pokazuje wielkość zmian w warstwie pośredniej, a drugi ich skutek w głowicy czytającej, gdy nic innego się nie zmienia. To kwadraty długości, więc się nie sumują. Resztę podajemy osobno.
- `--rodzina` (albo `--rodzina-plik`) dopisuje do zapisu nazwę rodziny zdania.

Przy dwóch i trzech źródłach program liczy też osobny przebieg dla każdego ich podzbioru i podaje **interakcje**: co robią razem ponad to, co robi każde z osobna. Są dwie liczby. Interakcja wektorów dotyczy samych zapisów: to średni kwadrat długości różnicy, nigdy ujemny. Interakcja energii dotyczy kwadratów ich długości: to różnica średnich dla całego zapisu głowicy, więc może być ujemna. **Druga nie oznacza pierwszej:** dwie niezależne zmiany w tę samą stronę nie mają interakcji wektorów, a kwadrat długości i tak rośnie bardziej niż suma.

Zapis JSON ma oprócz miar dla każdego zdania listę `wiersze`: jeden wiersz na zdanie i grupę. Układ opisuje początek pliku `netdbg/paths.py`.

S i N nie muszą się sumować do D, bo uwaga i skala normy nie są liniowe. Liczby dotyczą podanych zdań i jednego sposobu zastępowania. Program nie liczy udziałów ani przedziałów.

Średnia z innych zdań ma osobne wartości dla słowa 0, słowa 1 i dalszych słów, a każde zdanie waży tyle samo. Z `--rozmowa` miara obejmuje też słowa szablonu rozmowy.

Od warstwy źródeł liczymy w FP64, a stan przed nią i tablice RoPE pochodzą ze zwykłego przebiegu FP32. Na sztucznej sieci wynik zgadza się z osobnym, wolnym rachunkiem słowo po słowie, a 34 celowe błędy zostały wykryte (`tests/test_paths.py`). Na prawdziwym modelu tego polecenia jeszcze nie uruchomiono.

## Czas i pamięć

Zmierzone na 4 wątkach procesora, Linux, Python 3.13 ([pełne wyniki](checks/reference.json)):

| Co | Wynik |
|---|---|
| Przebieg, 5 tokenów / 117 tokenów | 38 ms / 158 ms |
| Zmiana w warstwie 23, liczona od tego miejsca | 14 ms |
| Ślad: pierwszy poziom / drugi | 34 ms / 61 ms |
| 14 prób wyłączenia | 0,2 s |
| Widok wag: pierwszy / następna głowica / neuron | 4,4 s / 1,2 s / 0,2 s |
| Pamięć: model i jeden przebieg | 842 MB |
| Pamięć: także widok wag i kod AIM | 1775 MB |

## Co sprawdzono

- **Zgodność z wzorcem** (transformers, 8 własnych zdań): największa różnica logitów 0,00008, wszędzie ta sama najlepsza odpowiedź. **Wynik nie jest identyczny co do bitu**: zgadza się 1–4% liczb. Sam wzorzec w dwóch swoich trybach różni się od siebie o 0,00005.
- **Mała sieć ze znaną odpowiedzią:** widoki znajdują wszczepioną głowicę kopiującą, dopasowującą, połączenie, powtórkę i martwą głowicę. W trzech losowych sieciach nie znajdują nic.
- **Kod AIM:** cztery głowice, dwa neurony i jeden cały MLP. Liczony w FP64 i zaokrąglony do FP32 daje te same bity co sieć. Liczony w FP32 różni się o najwyżej 0,000023. Strona powtarza to porównanie na każdym oglądanym zdaniu.
- **Szkic** to zawsze przybliżenie głowicy. Podana zgodność mówi, jak dobre na tym zdaniu.
- **Porównanie A/B:** takie same strony dają dokładnie zero w każdej liczbie. Zmiana w jednej warstwie jest znajdowana we właściwej warstwie i etapie: w każdej warstwie małej sieci i w sześciu warstwach SmolLM2 (24 próby z 24). Zepsuta część jest pierwsza na obu listach. Przywrócenie wszystkich części daje dokładnie drugą stronę.
- **Osobny rachunek A/B:** dwa niezależne programy w FP64 potwierdziły odległości i obie listy części na małych sieciach. Różnice mieszczą się w szumie FP32.
- **Czy testy łapią błędy:** w kopii kodu zrobiono 37 celowych błędów, po jednym naraz. Testy wykryły wszystkie ([lista](checks/ab_mutations.json)).
- **Strona** w Chromium, 1440 i 390 pikseli: wszystkie działania, bez błędów i bez połączeń na zewnątrz.

```bash
python -m unittest discover -s research/debugger/tests
```

```bash
node research/debugger/checks/page.js
```

Drugie wymaga Playwrighta. Porównanie z wzorcem (`checks/reference.py`) wymaga torch i transformers.

## Czego nie umie i czego nie sprawdzono

- Ślad zamraża uwagę, bramki i normalizację. Suma jest dokładna, ale skutków pośrednich nie widać.
- Wyłączenie jednej części nie wykrywa zapasowych dróg. „Bez wpływu” nie znaczy „niepotrzebna”. Pary w mapie przyczyn pokazują tylko niektóre z nich.
- Ślad liczy się tylko dla sieci bez zmian. Naraz jedno zdanie, najwyżej 160 tokenów.
- Słowa przy wagach pomijają wszystko, co dzieje się po MLP warstwy 0. Przy neuronach często nic nie mówią.
- Progi podobieństwa pochodzą z losowych obrotów. Prawdziwe wagi nie są losowe, więc próg przekracza wiele par: sam nie wystarcza.
- Widok wag nie szuka głowic patrzących według położenia, np. zawsze na poprzednie słowo.
- Grup K i V (`L5.K2`, `L5.V0`) nie da się wyłączyć osobno. Można je tylko obejrzeć.
- Import znalezisk sprawdzono wyłącznie na [wpisach wymyślonych](examples/findings.wymyslone.json). Plik z prawdziwego detektora wczytano na innym komputerze bez odrzuceń. Tutaj go nie było. `pass` strona pokazuje słowami: `any` to zwykły przebieg, `own` to przebieg po odjęciu wspólnych kierunków.
- **Windows:** testy przechodzą (Python 3.14, wersja `55410e9`, 117 testów, 1 pominięty). Pakiet `tokenizers` zastąpiono tam atrapą. Strony i prawdziwego SmolLM2 na Windows nie uruchamiano.
- Nie uruchamiano na macOS ani w innych przeglądarkach.

## Na tle innych narzędzi

Opis na podstawie dokumentacji i publikacji. Żadnego z tych narzędzi nie uruchamiano obok, więc nie wiadomo, czy dałyby te same wnioski.

| Narzędzie | W czym jest mocniejsze | Co jest tutaj inaczej |
|---|---|---|
| [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) | tysiące modeli, dojrzałe zmiany w trakcie biegu | gotowa strona, bez PyTorcha |
| [nnsight](https://arxiv.org/abs/2407.14561) | zmiany w modelach PyTorch, także dużych i zdalnych | krótki zapis zmian zamiast programu |
| [circuit-tracer](https://github.com/safety-research/circuit-tracer) i Neuronpedia | czytelniejsze cechy zamiast neuronów, cały graf naraz | bez dodatkowo uczonych modeli; za to części są mniej czytelne |
| [Rzut wag na słownik](https://arxiv.org/abs/2209.02535) (Dar i in.) | źródło pomysłu na słowa przy wagach | po stronie czytania dodany MLP warstwy 0 |
| Rozkład parametrów ([SPD](https://arxiv.org/abs/2506.20790), [VPD](https://www.goodfire.ai/research/interpreting-lm-parameters)) | szuka prostszych części niż głowice i neurony | tu części są takie, jakie ma model |

Własny jest widok AIM: część sieci jako program, który można uruchomić i porównać z siecią.

## Trzy ulepszenia, które pokażą najwięcej

1. **Mapa połączeń.** Mapa przyczyn mówi, które części są ważne, ale nie którędy działają. Następny krok to przecinanie po kolei połączeń między najważniejszymi częściami i narysowanie tych, które mają skutek.
2. **Czytelna reguła zamiast głowicy, na wielu zdaniach.** Dziś regułę można wstawić na jednym zdaniu (`L5.H6~takie_samo`). Sprawdzanie na setkach zdań pokaże, które głowice naprawdę dają się zapisać jako krótki kod. To najkrótsza droga do `decode` i `simplify`.
3. **Rozkład MLP na czytelne części.** W przykładzie większość wkładu dają bloki MLP, a ich neurony trudno nazwać. Potrzebne są uczone cechy albo rozkład parametrów, pokazywane w tym samym śladzie.

## Jak to przekierować

Wczytywanie modelu, w tym nazwa, rewizja i sumy plików, jest w `netdbg/model.py`. Innego modelu nie próbowano. Nowy rodzaj znaleziska dopisuje się w `netdbg/findings.py`, a nową regułę szkicu w `netdbg/rules.py`. Strona i polecenia korzystają z tych samych funkcji w `netdbg/session.py`.
