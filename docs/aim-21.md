# AIM 21.0 · Asystent od pliku do strony offline

[Zapytaj o zwrot](https://grzegorz2047.pl/aim-language/zwroty21.html) · [Lekcja z quizem](https://grzegorz2047.pl/aim-language/kurs.html#zwroty21) · [Pliki przykładu](../demos/zwroty21)

Wpisz „Gdzie oddać grę po zamknięciu?”, wybierz **Rynek** i dopisz „A książkę?”. Po potwierdzeniu przedmiotu rozwiń **Pokaż źródła**. Pierwszy wpis określa sposób zwrotu. Drugi wyjaśnia, dokąd pójść. Gra wymaga pracownika, a książkę można zostawić we wrzutni. Obie filie i zasady są fikcyjne.

## 20.1 · Zacznij od deklaracji

Zainstaluj [CLI](cli.md) i otwórz terminal w katalogu repozytorium. Jeżeli korzystasz z kodu źródłowego, zamiast `aim` wpisuj `python aim.py`. Do pracy wystarczy CPU. Do przeglądania gotowej strony wystarczy przeglądarka z WebAssembly.

```sh
aim check demos/zwroty21/zwroty.aim
aim build demos/zwroty21/zwroty.aim
```

W [zwroty.aim](../demos/zwroty21/zwroty.aim) odczyt `fact("zwrot", rzecz, pora)` zwraca klucz ze słownika `kanal_zwrotu`. Dopiero po trafieniu kolejny odczyt `fact("instrukcja", kanal, pora)` może użyć tego klucza. Oba korzystają z tej samej filii, daty i wersji danych. Przykład z innymi danymi znajdziesz w [Dojazdach](../demos/dojazd21/dojazd.aim).

`check` pokazuje pola potrzebne do osiągnięcia każdego celu i skrót planu ze słownikiem. `build` zapisuje obok kodu `.plan.json`, `.onnx` i `.safetensors`. Pliki modelu realizują wybór decyzji i maski dowodów dla maksymalnie czterech pasujących wpisów. Plan opisuje konkretną rozmowę. Host sprawdza aktualność i uprawnienia, przetwarza tekst, pobiera i cytuje dane. Sam plik ONNX przyjmuje liczby, więc do rozmowy użyj `assistant chat` lub spakuj cały projekt.

Masz projekt 20.0? Nadal działają jego polecenia katalogowe. [Przenieś aktywne lekcje do osobnego katalogu](fakty-21.md) poleceniem `aim assistant migrate`. Pozostaw oryginał do odczytu wcześniejszej historii.

## 20.2 · Zbuduj własną kopię bez liczenia skrótów

Utwórz pusty katalog `moja` i skopiuj do niego tylko `zwroty.aim` oraz `lexicon.json`. Dodaj kolejno dwie tabele. Każde z poleceń najpierw pokaże podgląd. Sprawdź wartości i zakresy, potem powtórz to samo polecenie z `--confirm KOD`, zastępując KOD wartością `token` z danego podglądu.

```sh
aim assistant add-source moja/zwroty.aim reguly --file demos/zwroty21/reguly.json --days 30
aim assistant add-source moja/zwroty.aim instrukcje --file demos/zwroty21/instrukcje.json --days 30
aim check moja/zwroty.aim
aim assistant chat moja/zwroty.aim
```

Dla własnych tabel sprawdź [format CSV, daty i dozwolone korekty](fakty-21.md). Data w pytaniu wskazuje dzień obowiązywania wpisu. Osobno sprawdzamy, czy dokument jest dziś aktualny. Brak lub konflikt w pierwszym odczycie wstrzymuje drugi.

## 20.3 · Dopowiedz, zmień albo usuń pole

```sh
aim assistant chat demos/zwroty21/zwroty.aim
aim assistant ask demos/zwroty21/zwroty.aim "Gdzie oddać grę po zamknięciu?" --scope rynek --json
```

W czacie wpisz pytanie z początku strony, potem `Rynek`, `A książkę?` i `Książka`. Przetestuj `/usun pora`, `/pole pora w_godzinach`, `/nowy` oraz `/koniec`. [Zasady dopowiedzeń i dat](rozmowa-21.md) wyjaśniają, kiedy dane przechodzą do kolejnej tury. Bieżący dzień ustala zegar w strefie Europe/Warsaw.

W czacie terminalowym możesz dodać nieznane słowo. Wpisz `/naucz książeczkę`, wybierz numer pola `rzecz` i wartość `ksiazka`. Enter anuluje, a `TAK` zapisuje lekcję. Potem ponów pełne pytanie. Rozpoczęcie nauki czyści kontekst. Strona HTML nie zapisuje lekcji.

Wybór książki w rozmowie działa jednorazowo. Aby zapamiętać odmianę w kopii projektu, użyj poniższego polecenia, sprawdź proponowaną zmianę i powtórz je z `--confirm KOD`.

```sh
aim assistant form moja/zwroty.aim "książkę" --field rzecz --value ksiazka
aim assistant history moja/zwroty.aim
aim assistant undo moja/zwroty.aim
```

Cofnięcie również wymaga własnego podglądu i potwierdzenia. Możesz usunąć wszystkie lekcje dla tej formy przez `aim assistant forget moja/zwroty.aim "książkę"`. Zmiany zapisują się w prywatnym pliku `zwroty.lessons.json`. Chronione słowa, daty, osoby i nazwy kontrolne nie mogą stać się prywatną odmianą. Gdy odmiana pasuje do dwóch wartości, asystent prosi o wybór.

## 20.4 · Napisz pierwszy test rozmowy

Zapisz poniższy plik jako `proba.json`. `today` ustala dzień testu. Każda rozmowa startuje z pustym stanem. Uruchomienie korzysta z publicznych danych i pomija prywatne zmiany autora.

```json
{
  "today": "2027-01-11",
  "conversations": [{
    "name": "Gra po godzinach",
    "turns": [
      {"say": "Gdzie oddać grę po zamknięciu?", "expect": {"decision": "CLARIFY", "missing_field": "filia"}},
      {"say": "Rynek", "expect": {"decision": "HIT", "inherited": ["pora", "rzecz"], "claims": ["R4", "I2"]}}
    ]
  }]
}
```

```sh
aim test demos/zwroty21/zwroty.aim proba.json
aim test demos/zwroty21/zwroty.aim demos/zwroty21/rozmowy.json
aim test demos/zwroty21/zwroty.aim demos/zwroty21/rozmowy.json -k "książkę" --json
```

Zamień w swoim teście `I2` na `I3`. Raport wskaże drugą turę, pola jawne i odziedziczone, oczekiwane identyfikatory oraz faktyczne dowody. `I3` dotyczy wrzutni. Przywróć `I2` i ponów test. Obowiązkowe jest `decision`. Opcjonalnie sprawdzaj np. `goal`, `fields`, `day`, `reason`, `value`, `explicit` i `options`. Raport zatrzymuje się na pierwszym błędzie w każdej rozmowie. Pełny zestaw zawiera 40 rozmów i 122 tury.

## 21.0 · Utwórz jeden plik HTML

```sh
aim pack moja/zwroty.aim --preview
aim pack moja/zwroty.aim --include reguly --include instrukcje --confirm KOD -o biblioteka.html
```

Zastąp KOD wartością `token` z podglądu, aby zatwierdzić dokładnie obejrzany zestaw i dzień publikacji. Bez opcjonalnego `--confirm` eksport obejmuje aktualną wersję jawnie wybranych źródeł. Źródła poza okresem ważności zatrzymają budowanie. Zajrzyj do listy `stale` w podglądzie.

W [lexicon.json](../demos/zwroty21/lexicon.json) ustaw `description` i `examples`, a w `labels` dla każdego pola dodaj pytanie `question` i nazwy opcji `values`. Na przykład `"filia": {"question": "W której filii?", "values": {"rynek": "Rynek"}}`. Etykieta zmienia treść przycisku. Nowe rozpoznawane sformułowania dodawaj do `forms`. Polecenie `check` ostrzega o frazach, których asystent nie może wybrać.

Przejrzyj treść tabel, cytaty i **cały publiczny słownik** przed udostępnieniem. Wybierz wszystkie źródła z podglądu, by nie pominąć np. wpisu sprzecznego z odpowiedzią. Gdy część danych jest prywatna, utwórz osobny projekt do publikacji. Strona zawiera plan, wpisy, ich dowody oraz program Wasm. Pomija prywatne lekcje, historię rozmów i ustawienia dostępu.

Otwórz plik bez internetu. Możesz obsłużyć rozmowę klawiszami Tab i Enter. Po zmianie dokumentu zbuduj nową stronę pod nową nazwą. Stara kopia zachowuje dane z chwili budowania. Po wygaśnięciu źródła odpowiedzi zależne od niego zostają wstrzymane. Cytaty wcześniejszych odpowiedzi są dostępne do końca sesji.

**Kontrola wydania** obejmuje `python -m unittest tests.test_project21 tests.test_dialog21 tests.test_facts21` oraz `node demos/zwroty21/check.cjs zwroty21.html` dla strony z oryginalnymi plikami demonstracyjnymi. Ten ostatni test wymaga Playwright z katalogu `site` oraz Chromium i Firefoksa. Nie mierzono jeszcze czasu samodzielnej pracy początkujących.
