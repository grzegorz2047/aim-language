# Import Qwena i nauka na podstawie źródeł

Możesz już uruchomić własny program AIM, w którym nauczyciel wskazuje jeden z podanych fragmentów tekstu. Wybrany numer trafia na wejście Twojego modelu. Osobny przykład Biblioteki pozwala uczyć mały model rozpoznawania zatwierdzonych pytań. Oba przykłady należą do eksperymentalnej części AIM Lab.

## Dwa importy, dwa zastosowania

```text
import "model:qwen3.5-2b"
import "lekcje.safetensors" as cytat
```

Pierwszy import deklaruje opcjonalnego nauczyciela. AIM zapisuje `aim.teacher` w obu formatach wag. `aim inspect` pokaże nazwę. Kompilacja, `aim run` i testy programu nie uruchamiają Qwena. Wagi GGUF pozostają w LM Studio. Dopiero `aim mentor` albo `aim library teach` wywołuje model przez lokalny program pomocniczy.

Drugi import włącza do programu klasyfikator AIM. Użyj `cytat(p.slowa)` w ramce jak w [uczen.aim](../demos/biblioteka18/uczen.aim). Plik powstaje przy eksporcie ucznia. Musi to być obsługiwany klasyfikator warstwowy SafeTensors. Sama końcówka pliku nie zapewnia zgodności. Umieść zależność w katalogu źródła lub jego podkatalogu i używaj `/`. Ścieżki bezwzględne, dyski, adresy URL i przejścia przez `..` są odrzucane. Dotychczasowy zapis `model cytat from "lekcje.safetensors"` nadal działa po definicji rekordu.

## Przygotowanie nauczyciela

Zainstaluj [CLI AIM](cli.md) lub użyj archiwum `python aim-18.0.pyz` zamiast `aim`. Dla automatycznej propozycji potrzebujesz [LM Studio z Qwen3.5-2B](https://lmstudio.ai/models/qwen/qwen3.5-2b). Sprawdź najpierw, czy masz już lokalny wariant Q4_K_M.

```sh
lms ls --llm
lms get qwen/qwen3.5-2b@q4_k_m --gguf
```

Drugie polecenie służy wyłącznie do pobrania brakujących wag. W naszej próbie zajęły około 1,94 GB. Wybierz `--device cpu` lub `--device gpu`. Pierwsze ustawienie wyłącza przenoszenie warstw na GPU. Drugie prosi LM Studio o przeniesienie jak największej liczby warstw na GPU. Możliwości zależą od sprzętu i środowiska. Gdy masz wiele wariantów, wczytaj właściwy wariant w LM Studio i sprawdź nazwę przez `lms ps`. Zamiast `--device cpu` podaj `--lms --model aim-qwen18`, jeżeli tak nazywa się Twoja instancja. Program zwalnia tylko instancję uruchomioną na potrzeby bieżącej próby.

## Własny program z cytatami

Pobierz [odbior.aim](../demos/biblioteka18/odbior.aim), [odbior.json](../demos/biblioteka18/odbior.json) i [odbior.test.csv](../demos/biblioteka18/odbior.test.csv) do jednego katalogu. Zawierają fikcyjne informacje o bibliotece. Program możesz najpierw sprawdzić bez LM Studio.

```sh
aim build odbior.aim
aim test odbior.aim odbior.test.csv
aim mentor odbior.onnx "W którym pokoju odbiorę zamówione książki?" --sources odbior.json --device cpu
```

W próbie na laptopie model wskazał cytat o pokoju 12, a program zwrócił `Odbiór zamówienia`. Pole `quote` jest dosłownym fragmentem z pliku. Pole `answer` zawiera odpowiedź, którą zapisałeś w AIM. Podstaw własny JSON z listą 2–8 różnych tekstów. Każdy zajmuje jeden wiersz i ma do 300 znaków. Razem mogą zajmować do 2000 bajtów UTF-8. Pytanie ma do 180 znaków.

W modelu zadeklaruj jedno pole `choice: u8 in 0..=3` dla trzech fragmentów. Dla innej liczby dostosuj górną granicę. Numery 1–3 odpowiadają kolejności w pliku. Wartość 0 oznacza odmowę. Zaprogramuj również tę ścieżkę. Pytanie i teksty trafiają do lokalnego procesu LM Studio. Mogą być widoczne w argumentach procesu lub jego dziennikach. Nie wstawiaj sekretów. To narzędzie nie zapisuje lekcji.

## Biblioteka ucząca się z książki

```sh
aim library init Czytelnik --refresh katarynka
aim library quotes Czytelnik
aim library ask Czytelnik "Od ilu lat dziewczynka była niewidoma?"
aim library teach Czytelnik "Od ilu lat dziewczynka była niewidoma?" --device cpu
aim library compare Czytelnik
```

Pomiń `--refresh katarynka`, żeby użyć czterech dołączonych cytatów bez internetu. Z tą opcją program pobiera [Katarynkę Bolesława Prusa z Wolnych Lektur](https://wolnelektury.pl/katalog/lektura/katarynka/). Sprawdza źródło i wersję treści, a następnie wybiera sześć fragmentów. Nie wysyła pytania do biblioteki. Zmienione wydanie wymaga ponownego sprawdzenia. Żaden adres z odpowiedzi Qwena nie jest otwierany.

Nauczyciel musi wskazać ten sam fragment po zmianie kolejności, a po jego usunięciu odmówić. To zmniejsza ryzyko przypadkowego trafienia. Nadal sprawdź sam cytat. Jeśli nauczyciel odmówi lub chcesz pominąć LM Studio, po sprawdzeniu numeru w `quotes` możesz użyć `aim library correct Czytelnik "Od ilu lat dziewczynka była niewidoma?" --id 3`. Przy istniejącej propozycji najpierw ją odrzuć poleceniem `aim library reject Czytelnik --confirm KOD` z pola `reject_code`.

Przejrzyj `before` i `after`, położenie cytatu oraz wyniki kontroli obu modeli. Jeżeli akceptujesz zmianę, zastąp `KOD` wartością `confirm`. Kolejne polecenia sprawdzą działanie ucznia bez nauczyciela i zapiszą jego modele w nowym katalogu.

```sh
aim library activate Czytelnik --confirm KOD
aim library ask Czytelnik "Od ilu lat dziewczynka była niewidoma?"
aim library ask Czytelnik "Ile kosztowała katarynka?"
aim library export Czytelnik Eksport
aim library compare Czytelnik
```

Aby cofnąć ostatnią lekcję, użyj `aim library rollback Czytelnik --confirm KOD` z bieżącym `rollback_code`. Eksport pozostaje osobną kopią. Zawiera słownik, cytaty i wagi. Przejrzyj je przed udostępnieniem.

**Granice uczenia.** Zatwierdzona lekcja zmienia klasyfikator AIM i słownik. Model zapamiętuje znormalizowane słowa wraz z pozycjami. Nową parafrazę może odrzucić. Nie aktualizuje wag Qwena i nie prowadzi samodzielnych poszukiwań w sieci. [Dalsze przykłady i ograniczenia](../demos/biblioteka18/README.md).
