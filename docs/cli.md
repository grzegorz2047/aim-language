# AIM Language 17.2 od instalacji do uruchomienia

**AIM 17.2** · [Biblioteka tekstowa](std-text.md) · [Wypróbuj filtr w przeglądarce](https://grzegorz2047.pl/aim-language/kurs.html#filtr)

Wybierz katalog zawierający [kompilator](../aim.py), [requirements.txt](../requirements.txt) i [przykłady](../examples). Do uruchomienia wystarczy CPU. Kod używa składni Pythona 3.10 lub nowszego. Zainstaluj wersję Pythona, dla której dostępne są biblioteki NumPy, ONNX, ONNX Runtime i SafeTensors. Pakiet sprawdzono w Windows na Pythonie 3.14.

## Windows i PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\aim.cmd --version
.\aim.cmd check .\examples\hello.aim
.\aim.cmd verify .\examples\hello.aim
```

Wynikiem ostatniego polecenia jest `hello world`. Polecenie `verify` kompiluje program w pamięci, więc pliki z przykładu pozostają bez zmian. Skrypt `aim.cmd` szuka Pythona w lokalnym katalogu `.venv`. Jeśli go nie znajdzie, użyje polecenia `python` ze ścieżki systemowej. Przy `run` i `devices` pierwszeństwo ma interpreter z `.venv-directml`, jeśli istnieje. [Jak wybrać urządzenie](urzadzenia.md).

## Linux i macOS

Używaj bezpośrednio `python aim.py` w środowisku z zainstalowanymi zależnościami.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python aim.py --version
python aim.py verify examples/hello.aim
```

## Instalacja polecenia aim

W PowerShell aktywuj środowisko przez `.\.venv\Scripts\Activate.ps1`. Jeśli skrypty są wyłączone, możesz pozostać przy `.\.venv\Scripts\python.exe aim.py` w katalogu repozytorium i tak zastępować polecenie `aim` w przykładach.

Ten krok jest opcjonalny. Po aktywacji osobnego środowiska w katalogu źródeł wykonaj `python -m pip install .`. Z dowolnego katalogu możesz potem uruchamiać `aim --version` i `aim build plik.aim`. Przykłady pozostają w katalogu projektu. Po zmianie źródeł ponów instalację. Używaj środowiska przeznaczonego tylko dla AIM. Moduły AIM mają ogólne nazwy, np. `runtime` i `models`, więc inny pakiet w tym samym środowisku może je zastąpić. Warianty powyżej korzystają bezpośrednio z plików projektu.

**Znaki specjalne w Windows** · Skrypt `aim.cmd` wykonuje powłoka `cmd.exe`, która może zinterpretować znaki `&`, `|`, `<`, `>`, `^` i `%NAZWA%`, zanim AIM otrzyma argumenty. Tekst `AT&T` może zostać ucięty, `kg>plik.txt` może nadpisać plik, a część po `&` może uruchomić polecenie. Gdy tekst zawiera takie znaki albo pochodzi od kogoś innego, użyj bezpośrednio `.\.venv\Scripts\python.exe aim.py run program.onnx 'AT&T'` albo polecenia `aim` zainstalowanego przez pip. W PowerShell ujmij tekst w apostrofy. W skryptach Pythona przekazuj argumenty jako listę do `subprocess.run`. Dane binarne i dłuższe teksty podawaj przez `--stdin` z pliku otwartego w trybie binarnym. W Windows PowerShell 5.1 potok z `Get-Content` może zamienić polskie litery na `?` i dopisać koniec wiersza. Poniższy przykład w Pythonie przekazuje plik `tekst.txt` bez zmiany bajtów. Wcześniej zbuduj model przez `python aim.py build demos/tekst17/filtr.aim` w aktywnym środowisku.

```python
import subprocess
import sys

with open("tekst.txt", "rb") as dane:
    subprocess.run([sys.executable, "aim.py", "run", "demos/tekst17/filtr.onnx", "--stdin"],
                   stdin=dane, check=True)
```

## Pierwsze dane wejściowe

Otwórz [filtr.aim](../demos/tekst17/filtr.aim). Wiersz `let kod = remove_spaces(input)` opisuje, jak przetworzyć podany tekst. Dopiero `print kod` wypisuje wynik. Wypróbuj dwa różne wejścia bez zapisywania plików z wagami.

W PowerShell użyj Pythona z utworzonego środowiska.

```powershell
.\.venv\Scripts\python.exe aim.py verify demos/tekst17/filtr.aim 'A 1 2'
.\.venv\Scripts\python.exe aim.py verify demos/tekst17/filtr.aim 'Ł ó d ź'
```

W Linuksie lub macOS użyj aktywnego środowiska.

```sh
python aim.py verify demos/tekst17/filtr.aim 'A 1 2'
python aim.py verify demos/tekst17/filtr.aim 'Ł ó d ź'
```

Oczekiwane wyniki to `A12` i `Łódź`. Tekst podajesz po nazwie źródła, w jednym argumencie. Jeśli zaczyna się od myślnika, wstaw przed nim osobne `--`, np. `python aim.py verify demos/tekst17/filtr.aim -- '- A 1'` w aktywnym środowisku. Wynik to `-A1`. Zobacz też [testy z oczekiwanymi wynikami](test-programu.md).

## Polecenia

W poniższej tabeli `aim` oznacza zainstalowane polecenie albo wywołanie przez `python aim.py` w aktywnym środowisku. W PowerShell możesz użyć `.\.venv\Scripts\python.exe aim.py`. Dla każdego polecenia możesz wywołać pomoc, np. `aim build --help`.

| Polecenie | Wynik |
|---|---|
| `aim test` | Znajduje pliki `*.test.aim` w bieżącym katalogu i jego podkatalogach. Pokazuje wszystkie nieudane asercje. |
| `aim test demos/tekst172 -k numery --json` | Wybiera testy po fragmencie nazwy i wypisuje raport JSON. |
| `aim test PROGRAM.aim TESTY.csv` | Porównuje wyniki całego programu z tabelą. Pliki CSV uruchamiaj jawnie. |
| `aim check program.aim` | [Sprawdza](sprawdzanie.md) kod, rozmiar sieci, importy i zbiory danych. Pomija uczenie i wykonanie. |
| `aim verify demos/tekst17/filtr.aim "A 1 2"` | Uruchamia program na podanym wejściu w obu formatach, z optymalizacją i bez. Zwraca jeden wspólny wynik. |
| `aim build program.aim` | Zapisuje obok źródła `program.onnx` i `program.safetensors`. Dla bloków `train` w programie sekwencyjnym zapisuje też klasyfikatory. W programie ramkowym zapisz je poleceniem `train`. W obu przypadkach wypisuje trafność treningu i walidacji. |
| `aim build -O program.aim` | Zapisuje [mniejsze pliki programu](optymalizacja.md) z końcówką `.opt.onnx` i `.opt.safetensors`. |
| `aim train program.aim` | [Trenuje](trening.md) klasyfikatory i zapisuje po dwa pliki dla każdego, np. `program.rgb.onnx` i `program.rgb.safetensors`. |
| `aim profile program.aim --json` | [Mierzy czas, rozmiar i pamięć procesu](profilowanie.md). |
| `aim inspect program.onnx --json` | Podaje [właściwości programu lub klasyfikatora](profilowanie.md). |
| `aim build -O --layout auto program.aim` | Wybiera [mniejszy wariant macierzy](rzadkie-wagi.md) dla każdego formatu. |
| `aim build --stream program.aim` | Zapisuje [model do pracy porcjami](strumienie.md) z końcówką `.stream.onnx` i odpowiednik SafeTensors. |
| `aim run program.stream.onnx --chunk-size 64 --stdin` | Czyta maksymalnie 64 bajty na porcję. Dodaj `--live`, jeśli dopuszczasz wcześniejsze wypisywanie. |
| `aim evaluate program.onnx test.csv --model rgb --threshold 90` | [Ocenia klasyfikator](ocena.md) na niezależnych danych i liczy odrzucone decyzje. |
| `aim replace program.onnx rgb nowy.safetensors` | Zapisuje [kopię z nowym klasyfikatorem](wymiana.md), zachowując oryginał. |
| `aim audit program.onnx program.updated.onnx --model rgb --require-change` | [Sprawdza zakres zmian](audyt.md). Opcja `--require-change` wymaga zmiany przynajmniej jednej wartości wag lub przesunięć. |
| `aim run program.stream.onnx --save-state sesja.state --bytes 100 1` | [Zapisuje stan](wznawianie.md) po porcji bez sygnału końca danych. |
| `aim run program.stream.onnx --resume sesja.state --bytes 100 255` | Wznawia ten sam program i kończy wejście, jeśli pominięto `--save-state`. |
| `aim tune program.aim --model sensor --hidden 0 4 8` | [Porównuje sieci](dobor.md) na walidacji i eksportuje wybrany klasyfikator. |
| `aim promote program.stream.onnx sesja.state --model sensor --validate control.csv` | [Przenosi wyuczone parametry](promocja.md) po audycie i walidacji do nowej kopii. Użyj `--per-class` do osobnej kontroli każdej klasy. |
| `aim run program.onnx "Łucja"` | Uruchamia sam model na tekście zakodowanym w UTF-8. |
| `aim run program.safetensors --stdin --trace` | Czyta bajty do końca strumienia i osobno pokazuje kroki sieci. Śledzenie jest dostępne w SafeTensors. |

Polecenia `build` i `train` zastępują wcześniejsze pliki wynikowe o tych samych nazwach. Przechowuj importowane modele w oddzielnym katalogu. Ścieżki w kodzie AIM są względne wobec pliku źródłowego. Na przykład w katalogu `examples` zapis `"models/color.onnx"` wskazuje [klasyfikator](../examples/models/color.onnx). W napisach używaj ukośnika `/` albo podwójnego `\\`.

### Wejście i wynik

Dla programów sekwencyjnych `run` i `verify` bez danych korzystają z pustego wejścia. Wybierz najwyżej jeden sposób podania danych. Tekst `42` składa się z bajtów 52 i 50, a `--bytes 42` przekazuje jeden bajt 42. Do plików binarnych użyj `--stdin` w powłoce, która zachowuje surowe bajty. Program wypisuje dokładne bajty na stdout. Diagnostyka trafia na stderr. Kod procesu 0 oznacza powodzenie, 1 błąd programu lub pliku, 2 błąd składni polecenia. [Statusy modelu ONNX](format.md) są osobnym interfejsem.

[Praca na ramkach](aim-4.0.md) obejmuje `--target frames`, `--rows PLIK.csv`, `--rows-json`, `--precision`, zapis stanu oraz `train --batch N`.

[Planowanie](aim-5.0.md) obejmuje `check`, `build --target plan`, `train`, `run` i `verify` z `--jobs` oraz opcjonalnym `--deadline`. Wynik `--json` można wczytać do [widoku drukarek](widok-planu.md). Wagi zaktualizujesz przez `improve-plan`, a wynik sprawdzisz przez `audit --model proposer`.

[Testy jednostkowe i przypadki programu](test-programu.md) działają w obu formatach wag. Uruchom `aim test demos/tekst17/tekst.test.aim` dla nazwanych testów funkcji. Polecenie `aim test PROGRAM.aim TESTY.csv` sprawdza wyjście całego programu.

Podawaj pełne nazwy opcji. Skróty, np. `--rows-j`, kończą się błędem i kodem 2, dzięki czemu literówka nie włączy innej opcji. `run --rows PLIK.csv` i `verify --rows PLIK.csv` czytają te same rekordy z pliku. `verify` dodatkowo porównuje oba formaty. Do sprawdzenia spodziewanych wyników użyj `aim test`.

## Kompilator w jednym pliku

[Skrypt pakujący](../tools/package_aim.py) tworzy przenośne archiwum kodu Pythona `.pyz`. Uruchom w katalogu repozytorium następujące polecenia.

```powershell
.\.venv\Scripts\python.exe .\tools\package_aim.py --output .\dist\aim-17.2.pyz
.\.venv\Scripts\python.exe .\dist\aim-17.2.pyz --version
.\.venv\Scripts\python.exe .\dist\aim-17.2.pyz verify .\examples\train.aim --bytes 230 32 55
```

Ostatnie polecenie zwróci `2`. Aby przenieść narzędzie, skopiuj plik `.pyz` i `requirements.txt`. Na drugiej maszynie zainstaluj zależności w środowisku Pythona. Do kompilacji własnego programu dołącz jego źródło, importowane modele i ewentualne pliki CSV. Do uruchomienia gotowego programu wybierz tylko jeden [plik wynikowy](format.md).

## Przewodniki według wydania

**AIM 17.0** · [Przewodnik](aim-17.md) · [aim learn](nauka-17.md) · [Własne zwroty](trasy-17.md) · [aim serve](serwer-16.md) · [aim history](historia-16.md)

**AIM 16.0** · [Katalog REST i nowe ustawienia](rest-16.md) · [aim tool](../demos/spacer/README.md) pobiera odpowiedź JSON po zgodzie na konkretny odczyt. W bieżących źródłach uruchom `python aim.py tool --settings demos/spacer/settings.json --ask "Kiedy na spacer w Warszawie?"`. Samo polecenie pokazuje propozycję bez kontaktu z siecią. Dodaj `--fixture demos/spacer/przyklad.json` do próby offline albo `--live` do jednego odczytu po potwierdzeniu.

**AIM 15.0** · [Przewodnik i przykłady](aim-15.md) · [aim evolve oraz aim diff --project](ewolucja.md)

**AIM 14.0** · [aim pack --from-csv](tabela.md) · [aim schema i aim action](schemat.md) · [aim csv-check](kolumny.md)

**AIM 13.0** · [Przewodnik i przykłady](aim-13.md) · [aim pack](pakowanie-html.md) · [aim diff](porownanie-13.md) · [aim generation](pokolenia.md) · [aim devices i run --device](urzadzenia.md)

**AIM 12.0** · [aim agree](reguly12.md) · [adapter i probe](adaptery.md) · [czat](czat12.md)

**AIM 11.0** · [aim chat](pamiec-10.1.md) uczy się nazw po potwierdzeniu. [Sprawdź kandydata](kandydat-10.2.md), [wyeksportuj wagi lub cofnij zmianę](wersje-11.md). [aim study](proba-11.md) służy do odrębnej oceny użyteczności. Czat i uczenie ogólne są eksperymentalne.

**AIM 10.0** · [aim offers](oferty.md) porównuje koszty, [aim resolve](braki.md) wyjaśnia wpływ braków w danych, [aim evidence](dowody.md) sprawdza cytaty. W przeglądarce wypróbuj [Playground](playground.md) lub [pełny katalog](katalog.md).

**AIM 9.0** · [Wyjaśnienia decyzji przez aim why](dlaczego-nie.md) · [Stabilne polecenia aim text](tekst-edytor.md) i [trenowanie z deklaracji .aim](tekst-model.md). `aim text studio` otwiera eksperymentalny [Notatnik](notatnik.md). Sieć kontekstowa jest eksperymentalna. Szczegóły opcji wyświetlisz przez `aim text --help` i `aim text scan --help`.

**AIM 8.0** · [Nazwane porty i długości](porty-7.md), [batch z parametrem --shared](partie-7.md), [aim cost](koszt-modelu.md), [aim bundle i aim inspect KATALOG](pakiet.md). [Migracja z 7.0](aim-7.0.1.md).

**AIM 7.0** · [Łączenie kroków](aim-7.0.md), [generator](generowanie.md) i [raster](raster.md) działają z `check`, `build`, `test`, `verify`, `inspect` i `run`. Dla karty lub obrazu przekaż jeden rekord przez `--bytes` albo `--stdin`. Polecenie `aim writer --help` opisuje uczenie, śledzenie i audyt.

**AIM 6.0** · `aim build` rozpoznaje [record, decide](aim-6.0.md) i [recognize](odczyt.md) po kodzie źródłowym. Użyj `aim inspect MODEL`, `aim run MODEL --rows DANE.csv --json`, `aim verify ŹRÓDŁO.aim --rows DANE.csv --json` oraz `aim reader --help`. Błąd wiersza daje kod zakończenia 1. Sprawdź `status` każdej odpowiedzi.
