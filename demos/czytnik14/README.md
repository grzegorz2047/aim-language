# Czytnik • 100 polskich notatek dla Duetu

Porównujemy prosty czytnik regułowy, jedną lokalną wersję Qwen i poprawnie wypełniony formularz. Odpowiedzi przechodzą przez ten sam [walidator Duetu](../../site/lab13-core.mjs). To próba diagnostyczna na 100 nowych, fikcyjnych notatkach. Autor znał walidator. Próbę z niezależnymi autorami i większym modelem trzeba przeprowadzić osobno.

## Wyniki na 100 notatkach

| Metoda | Dokładne listy | Listy z pytaniem lub ostrzeżeniem | Zbędne ostrzeżenia | Rozbieżności bez ostrzeżenia | Brakujące pozycje |
|---|---:|---:|---:|---:|---:|
| Reguły | 56 | 46 | 17 | 22 | 55 |
| Qwen2.5 0.5B Instruct GGUF | 46 | 71 | 22 | 6 | 38 |
| Formularz ze wzorca | 100 z założenia | 62 | 52 | 0 | 0 |

Qwen poprawił 16 list względem reguł, a zepsuł 26. W próbce zdań opisowych poprawnie odczytał 4 z 10 list, gdzie reguły nie odczytały żadnej. Przy brakującym czasie reguły rozpoznały 7 list, a Qwen jedną. Ostrzeżenie często pojawiało się nawet dla wzorca. Dlatego nadal warto pokazywać oryginał obok propozycji i pozwalać użytkownikowi sprawdzić każdą pozycję.

**Co umknęło walidatorowi przy Qwenie?** W notatce 35 zniknęło strojenie trwające kwadrans. W 58 czytnik potraktował „pomiń plakietki” jako zadanie. W 72–74 pominął pozycje bez czasu. W 82 odwrócił kolejność kredek i klocków. Ostatni przypadek jest różnicą według ustalonej miary, chociaż obie pary nazw i czasów były poprawne.

Na Windows, po jednym wątku obliczeń CPU, pierwszy przebieg zebrał 82 odpowiedzi. Drugi dokończył pozostałe 18. Razem z uruchamianiem i zatrzymywaniem serwera zajęły 466,60 s. Mediana pełnego żądania wyniosła 4448,25 ms, a 95. percentyl 10 626,5 ms. Maksymalna pamięć robocza serwera wyniosła 698 456 KiB. W osobnym pomiarze samych reguł odczyt 100 notatek trwał średnio 1,648 ms, przy szczytowym RSS procesu Node 55 400 KiB. Obciążenie komputera zmieniało się w trakcie prób. Te wyniki ilustrują jedną konfigurację.

## Powtórzenie bez modelu

Z katalogu repozytorium i przy zainstalowanym Node.js 22 lub nowszym wykonaj

```sh
node --test demos/czytnik14/test.mjs
node demos/czytnik14/score.mjs demos/czytnik14/qwen.json
```

[Notatki TSV](notatki.tsv) zawierają grupę, tekst i wzorcowe pary nazwy z liczbą minut. Numer wiersza od 1 identyfikuje notatkę. Dane obejmują m.in. skreślenia, powtórki, cytaty, pół godziny i brak czasu. [Odpowiedzi modelu](qwen.json) i [wyniki](wyniki.json) można sprawdzać bez uruchamiania llama.cpp. Polecenie `node demos/czytnik14/score.mjs` bada sam formularz i reguły.

- **Formularz** otrzymuje wzorcowe pola zadania i czasu. To kontrola zachowania walidatora dla poprawnych danych. Wynik nie mierzy czasu ani błędów człowieka przepisującego notatkę.
- **Reguły** dzielą tekst po przecinku, średniku, kropce lub końcu wiersza. Czytają liczbę minut przy nazwie oraz wybrane jawne oznaczenia braku czasu. Są celowo proste.
- **Qwen** otrzymuje tekst bez etykiety, wzorca i nazwy grupy. Używa instrukcji i schematu z Duetu, temperatury 0, ziarna 13 i limitu 96 tokenów na odpowiedź. Ucięty wynik wymaga pytania. Nie jest usuwany z oceny.

## Własny pomiar lokalny

Potrzebujesz zaufanego programu llama-server, wag GGUF, Pythona 3.10+ i Node.js. Nie ma pobierania. Ścieżki zastąp własnymi. Polecenie zapisuje nowy plik.

```sh
python demos/czytnik14/qwen.py --server /sciezka/llama-server --model /sciezka/qwen.gguf --out proba.json
node demos/czytnik14/score.mjs proba.json ocena.json
```

Skrypt uruchamia własny proces na 127.0.0.1 z losowym portem i jednorazowym kluczem przekazanym w pamięci. Sprawdza odrzucenie niewłaściwego klucza. Model działa offline na CPU, po jednym wątku przetwarzania wejścia i generowania, z pojedynczym równoległym żądaniem. Serwer kończy działanie po próbie. Nie ma operacji na zadaniach użytkownika.

Limit procesu wynosi 350 sekund. Po jego osiągnięciu program zachowuje ukończone odpowiedzi w ustalonej losowej kolejności. Jeśli potrzeba kolejnej sesji, użyj tych samych plików i dopisz `--resume proba.json --out dalszy-ciag.json` zamiast poprzedniego `--out`. Wznawianie obejmuje wyłącznie pozostałe notatki. Porównanie parami zawsze obejmuje te same ukończone wiersze.

## Jak czytać raport

`exact` wymaga zgodności całej listy z kolejnością, nazwami i czasami po ujednoliceniu wielkości liter, odstępów i NFC. `required` dotyczy notatek z brakującym czasem. Zero oznacza brak czasu. `ask` zlicza listy z co najmniej jednym ostrzeżeniem lub niepoprawnym formatem. `silent` oznacza błędną listę lub brak czasu bez ostrzeżenia. `falseAlarm` to ostrzeżenie dla poprawnej, kompletnej listy. Powtórzone nazwy mogą wywołać celowe ostrzeżenie. `missing` liczy brakujące pozycje po nazwie z uwzględnieniem liczby wystąpień. `sameBytes` porównuje gotowe rekordy czasów planisty bez nazw, na kompletnych wzorcach. Taka zgodność nie sprawdza poprawności nazw.

Pola `fixedByQwen` i `brokenByQwen` podają numery odpowiednio poprawionych i zepsutych list względem reguł. Czasy modelu obejmują lokalne żądanie i odpowiedź. Pamięć dotyczy maksymalnego zbioru roboczego procesu serwera na Windows lub VmHWM na Linuksie. Skrypt oceny podaje osobno czas wykonywania samych reguł i maksymalny RSS całego procesu Node. Są to różne zakresy pomiaru.
