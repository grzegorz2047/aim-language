# Ogonek · AIM Lab 07

**Przywróć polskie znaki i sprawdź każdą propozycję.** Wklej tekst, zobacz zmiany obok oryginału, popraw wybrane wyrazy i zapisz nowy plik. Program pracuje na CPU, bez sieci, konta i zewnętrznych usług. Korzysta z własnej małej sieci znakowej.

Wpisz `Czy w piatek pojdziemy na lake?`. Otrzymasz `Czy w piątek pójdziemy na łąkę?`. Tego zdania nie ma w materiale treningowym ani w miejscowej próbie kontrolnej. Model bywa też zawodny. W dostarczonym liście spróbuj samodzielnie cofnąć błędną zmianę „poczty” na „póczty”.

![Dwa pola tekstu. Oryginał listu po lewej i propozycje przywrócenia polskich znaków po prawej](../examples/lab7/studio.png)

[Próba 2000 zdań spoza materiału autorów](proba-ogonka.md) · [Pomiar z C](laboratorium-7-pomiar.md) · [Indeksy zamiast 243 bajtów](laboratorium-7-indeksy.md) · [Droga do modelu kontekstowego](plan-9.0.md)

**Zacznij od fragmentu, w którym brakuje polskich znaków.** Przy wczytaniu oryginalnego tekstu bez celowego usuwania znaków program zaproponował zbędne zmiany w 964 z 2000 badanych zdań. Przed skopiowaniem lub zapisaniem wyniku porównaj go z oryginałem.

## Obsługa

Po [instalacji AIM](cli.md) w Windows uruchom [Ogonek.cmd](../examples/lab7/Ogonek.cmd) lub przeciągnij na ten skrót plik TXT. Skrót korzysta z Pythona w `.venv` projektu, a w razie jego braku z polecenia `python`. Na innych systemach uruchom `python examples/lab7/ogonek.py` z katalogu głównego projektu w aktywnym środowisku AIM. Okno wymaga Tk.

1. Kliknij **Wyczyść** i wklej wiadomość lub użyj **Otwórz TXT** (`Ctrl+O`). Obowiązuje limit 100 000 znaków, tekst UTF-8 bez znaków NUL.
2. Kliknij **Przywróć znaki** lub naciśnij `Ctrl+Enter` w polu tekstu. Fiolet wyróżnia zmiany, żółty możliwe warianty, zieleń aktualnie wybrany wyraz. Wielkie i małe litery, odstępy, podziały wierszy oraz istniejące polskie znaki pozostają zachowane.
3. **Następne** przechodzi między propozycjami. Przycisk **Do wyboru** prowadzi do wyrazów z krótkiej listy wieloznaczności. Dla „sad” i „sąd” oraz „paczki” i „pączki” domyślnie pozostaje oryginał. **Kolejny wariant** przełącza dostępne formy. Licznik pokazuje wszystkie wystąpienia z tej listy, także po ręcznym wyborze.
4. Kliknij w podglądzie „póczty” i użyj **Przywróć**, aby wrócić do „poczty”. Możesz też wskazać wyraz pominięty przez model. **Własny zapis** pozwala dodać brakujące polskie znaki bez zmiany pisowni podstawowej. Inne poprawki wprowadź po lewej, a następnie ponów obliczenie. Zastąpi ono dotychczasowe wybory.
5. Przeczytaj także pozostały tekst, szczególnie nazwiska, nazwy własne i słowa obcojęzyczne. **Kopiuj** umieszcza aktualny wynik w schowku systemowym. **Zapisz wynik** (`Ctrl+S`) zapisuje UTF-8 wyłącznie do nowego pliku TXT.

Program stara się pominąć m.in. typowe adresy WWW i e-mail, słowa z cyframi, hasztagi i fragmenty w pojedynczych znakach grawisu. To prosta reguła dla tekstu. Nie stosuj edytora do kodu, plików konfiguracyjnych ani dokumentów z formatowaniem. Podgląd nie zastępuje korekty człowieka.

## Praca bez okna

```powershell
python examples/lab7/ogonek.py examples/lab7/list.txt --stdout
python examples/lab7/ogonek.py examples/lab7/list.txt --stdout --model safetensors
python examples/lab7/ogonek.py examples/lab7/list.txt --stdout --raw
```

Polecenia wypisują UTF-8. Z `--stdout` bez ścieżki program czyta standardowe wejście. Opcja `--raw` omija ręczną listę wieloznaczności i pokazuje efekt samej sieci wraz z niezbędnym przygotowaniem oraz odtworzeniem tekstu. Unikaj przekierowania wyjścia do pliku wejściowego. Domyślna aplikacja używa [marks.onnx](../examples/lab7/marks.onnx), alternatywą jest [marks.safetensors](../examples/lab7/marks.safetensors) z wykonawcą AIM.

## Jak powstaje propozycja

To klasyfikator znakowy uczony do odtwarzania liter na podstawie otoczenia w słowie. Nie tworzy dalszego ciągu tekstu. Nie zna znaczenia zdania. Dla „sad” w wyrażeniach „kwitnie sad” oraz „orzeka sad” dostaje taki sam kontekst. Dlatego niektóre pary pozostawiamy do ręcznego wyboru.

1. [Trening](../examples/lab7/train.py) korzysta z [autorskiego materiału](../examples/lab7/train.txt). Zdejmuje polskie znaki i dla każdej kandydatury odczytuje z oryginału docelową klasę. W przykładach treningowych jest 5158 takich pozycji. Sieć ma 243 wejścia, 64 ukryte neurony ReLU i trzy wyniki. Adam wykonuje 40 epok z ziarnem 2027. W końcowym kroku wagi są przeskalowane i zaokrąglone do liczb całkowitych przechowywanych jako float32.
2. [Warstwa tekstowa](../examples/lab7/ogonek.py) wybiera w słowach tylko litery `a c e l n o s z` bez znaków diakrytycznych, także wielkie. Każde wejście obejmuje cztery pozycje z lewej, literę środkową i cztery z prawej. Zapis każdej pozycji ma jedną jedynkę na 27 miejsc, od `a` do `z` i granicę wyrazu. Litery poza środkiem służą wyłącznie jako kontekst. Program nie wykracza poza granice bieżącego wyrazu.
3. [marks.aim](../examples/lab7/marks.aim) definiuje rekord `Window` i załącza wytrenowane [wagi](../examples/lab7/weights.safetensors). Skompilowany graf liczy obie warstwy, wybiera największy wynik i zwraca bajt. Klasa 0 zostawia literę, 1 proponuje odpowiednio `ą ć ę ł ń ó ś ż`, a 2 daje `ź` wyłącznie dla `z`. Przy klasie 2 na innej literze pozostaje oryginał.
4. Python przywraca wielkość liter, scala wynik z tekstem i stosuje jawną listę wieloznaczności `AMBIGUOUS`. Nazwa pliku, interfejs, reguły pomijania adresów i wybory użytkownika nie wchodzą do wag.

Graf przyjmuje `uint8[B,243]` i zwraca `output` typu `uint8[B,1]` oraz `length` i `status` typu `int64[B]`. Dla prawidłowych rekordów długość wynosi 1, status 0. Zadbaj o prawidłowość danych przed wywołaniem, bo model nie sprawdza poprawności kodowania. Samodzielne inne aplikacje mogą skorzystać z `encode(text)`, `Editor().infer(rows)` lub od razu z `Editor().restore(text)`.

## Jakość i ryzyko niepotrzebnych zmian

Usunęliśmy polskie znaki z [40 innych wypowiedzi tego samego autora](../examples/lab7/audit.txt). Próba ma 1711 znaków, 246 słów i 790 pozycji przekazanych do grafu. Każdy z 40 wierszy jest oddzielnym zdaniem.

| Wynik | Sieć bez listy wyjątków | Domyślne propozycje |
|---|---:|---:|
| Odtworzone znaki spośród 174 braków | 138 | 138 |
| Brakujące znaki po przetworzeniu | 36 | 36 |
| Zbędne zmiany zwykłych liter | 20 | 19 |
| Wyrazy w pełni poprawne, łącznie z niewymagającymi zmian | 195 / 246 | 196 / 246 |
| Całe zdania bez błędu | 11 / 40 | 12 / 40 |

Model niepotrzebnie zmienił m.in. „czas” na „czaś”. W „paczki” może zabraknąć znaku, gdy w zdaniu chodzi o ciastka. Lista wieloznaczności pozostawiła do decyzji człowieka pięć wystąpień. Próbka jest mała, a autor wspólny dla obu zbiorów.

[Osobna próba na 2000 zdaniach UD Polish LFG](proba-ogonka.md) ujawnia istotne ograniczenie. Domyślna propozycja odtworzyła 2940 z 4591 słów wymagających zmian, ale zmieniła też 942 z 7383 słów, które były poprawne. W tej próbie prosty słownik odzyskał mniej słów, popełniając jednocześnie znacznie mniej zbędnych zmian. Używaj Ogonka jako narzędzia do przeglądu.

## Szybkość

**C wygrało.** Dla partii 2048 pozycji standardowy graf AIM potrzebował ok. 3,29 ms, a wyspecjalizowane C 0,066 ms. C korzysta z faktu, że w rekordzie o 243 bajtach tylko dziewięć pozycji ma wartość 1. [Porównanie z C](laboratorium-7-pomiar.md) opisuje także koszty budowy, czasy uruchomienia, warianty całkowitoliczbowe i metody używające tablic. [Eksperyment z dziewięcioma indeksami](laboratorium-7-indeksy.md) dotyczy oddzielnego grafu. Aplikacja używa standardowego modelu.

Osobno zmierzyliśmy obsługę wszystkich 1711 znaków materiału kontrolnego w aplikacji na tym samym komputerze. Każda seria obejmuje 21 powtórzeń, po jednorazowym utworzeniu edytora i pierwszym wywołaniu. Czasy w ms podajemy dla [pierwszego pomiaru](../examples/lab7/timing.json) z dużymi wahaniami i [spokojniejszego powtórzenia](../examples/lab7/timing-repeat.json).

| Czynność | Seria 1 | Seria 2 |
|---|---:|---:|
| Jednorazowe utworzenie edytora, w tym inicjalizacja bibliotek i załadowanie modelu | 1815,05 | 603,87 |
| Pierwsza propozycja | 4,55 | 5,09 |
| Samo przygotowanie 790 rekordów, mediana | 22,01 | 1,18 |
| Sam graf z kontrolą wyników, mediana | 14,43 | 1,40 |
| Pełny tekst wejściowy → tekst wynikowy, mediana | 35,56 | 3,85 |

Ostatni wiersz obejmuje przygotowanie danych, wykonanie grafu, konwersję liter, obsługę wariantów i scalenie tekstu. Nie obejmuje startu procesu Pythona, odczytu pliku, GUI ani zapisu. Poszczególne etapy mierzyliśmy osobno, więc nie należy dodawać median. W pierwszej serii czas pełnego tekstu wahał się od 14,59 do 163,67 ms, w drugiej od 2,85 do 10,09 ms. Ta rozbieżność utrudnia prognozowanie czasu na innym komputerze.

## Jak odtworzyć wynik

```powershell
python examples/lab7/evaluate.py
python aim.py verify examples/lab7/marks.aim --rows examples/lab7/marks.csv --json
python aim.py test examples/lab7/marks.aim examples/lab7/marks.test.csv
python -m unittest discover -s tests -p test_lab7_ogonek.py -v
```

Pierwsze polecenie sprawdza jakość i czas bez zapisywania notatek. W CSV są trzy przypadki, środkowe litery badanych okien to `n` w „na”, `z` w „zolta” oraz `z` w „zrodlo”. Oczekiwane odpowiedzi to `[0]`, `[1]` i `[2]`. Testy porównują świeżą kompilację i dostarczone pliki z niezależnym obliczeniem na liczbach całkowitych dla zbiorów treningowego i kontrolnego.

Do użycia edytora wystarczają gotowe modele. Aby ponownie wytrenować sieć i zbudować oba pliki, uruchom poniższe polecenia w kopii projektu. Nadpiszą lokalne wagi i artefakty modelu. Różnice obliczeń zmiennoprzecinkowych podczas treningu mogą wpłynąć na wyniki na innym sprzęcie.

```powershell
python examples/lab7/train.py
python aim.py build examples/lab7/marks.aim
python examples/lab7/evaluate.py
```
