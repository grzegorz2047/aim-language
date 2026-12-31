# Asystent kursu • AIM 20.0

[Uruchom przykład](https://grzegorz2047.pl/aim-language/kurs20.html). Możesz zapisać stronę jako plik HTML i ponownie otworzyć ją bez sieci. Fikcyjna pracownia ma dwie grupy. Prowadzący zmienił salę tylko grupie B i tylko na 11 stycznia 2027.

## Sprawdź zmianę sali

1. Przy pytaniu „Gdzie jest pracownia?” wybierz **Grupa B**. Zobaczysz salę 7. Rozwiń „Zobacz cytat z pliku” przy ogłoszeniu prowadzącego, aby przeczytać wpis `ZB`, i porównaj go z poprzednim wpisem `PB`.
2. Przełącz na **Plan bazowy**. Przed ogłoszeniem zajęcia miały odbyć się w sali 12. Wróć do **Po zmianie** i wybierz **Grupa A**. Tu wciąż obowiązuje sala 12.
3. Kliknij pytanie o termin albo cenę. Obie grupy mają zajęcia 11 stycznia. Kurs kosztuje 49,50 zł.

## Dodaj własne pytanie

Kliknij **+ Nowe pytanie**, aby wypróbować „W której sali się spotykamy?”, albo wpisz inny tekst i wybierz **Zapytaj**. Przy nieznanym sformułowaniu wskaż cel **Sala**. Dopóki nie wybierzesz **Zapamiętaj w tym oknie**, ponowne zadanie pytania będzie wymagało wskazania celu.

Po zapisaniu lekcji zmieniaj plan i sprawdź, czy odpowiedź uwzględnia zmianę sali. Pamięć przechowuje sformułowanie oraz cel dla wybranej grupy. Zadaj to samo pytanie dla drugiej grupy, a przykład znów poprosi o wybór celu. Wybierz **Cofnij ostatnią lekcję**, by usunąć ostatnie przypisanie. Przycisk **Zacznij od nowa** albo przeładowanie strony usuwa wszystkie przypisania. W oknie mieści się do 20 lekcji.

Wybierz **Nie zapisuj**, aby pozostawić odpowiedź bez dodawania lekcji. Przycisk **Usuń z pamięci** usuwa jeden wybrany wpis i zachowuje pozostałe. Przy ponownym użyciu lekcji interpunkcja ma znaczenie.

Gotowe pytania pochodzą z projektu startowego CLI. Spróbuj też pytania kontrolnego „Ile osób jest w grupie?”. Materiały nie potwierdzają tej informacji. Takie pytania są rozpoznawane także po zmianie interpunkcji. Przy wykryciu grupy, daty, liczby lub negacji w treści wpisz pytanie bez tych warunków i wskaż grupę przyciskiem. Wykrywanie opiera się na prostych wzorcach. Na karcie źródła sprawdzisz datę kontroli dokumentu osobno od terminu zajęć.

## Co robi program AIM

- [Generator](build.py) wywołuje `aim_lang.assistant.core.initialize` w katalogu tymczasowym. Przygotowuje dwie wersje tego samego zestawu dokumentów, przed dołączeniem ogłoszenia i po nim. Dla każdej z dwóch grup i trzech intencji pobiera rozstrzygnięcie przez `Project.fact` i `aim_lang.assistant.sources.query`. Sprawdza cytaty, wersje plików oraz wskazane wartości. Wszystkie 12 wyników wraz z cytatami trafia do HTML.
- [wybor.aim](wybor.aim) otrzymuje grupę, cel i sześć identyfikatorów potwierdzonych wpisów bieżącej wersji. Identyfikator 0 sygnalizuje brak potwierdzenia. AIM zwraca wskazanie odpowiedzi, potrzebę dopytania lub odmowę. Kolejność wpisów różni się między wersjami, więc numer nie ma sensu poza konkretnym planem.
- [Interfejs](widok.html) rozpoznaje znane pytania według tekstu po ujednoliceniu wielkości liter, odstępów i zapisu Unicode NFC. Przy nowym pytaniu to użytkownik wybiera jego znaczenie. Przeglądarka uruchamia skompilowany model AIM w WebAssembly. Używa dostępnych w pliku rozstrzygnięć. Nie pobiera nowych dokumentów, nie trenuje wag, nie zapisuje rozmów na dysku i nie wysyła ich z przeglądarki. Rzeczywiste uczenie modelu odbywa się w projekcie CLI.

## Zbuduj i sprawdź przykład

Po [instalacji AIM](../../docs/cli.md) otwórz katalog główny repozytorium i aktywuj środowisko Pythona.

```sh
python demos/kurs20/build.py --output dist/kurs20.html
python aim.py test demos/kurs20/wybor.aim demos/kurs20/wybor.test.csv
```

Otwórz `dist/kurs20.html` w przeglądarce. Generator sprawdza po 47 przypadków w SafeTensors i ONNX. [Testy programu](wybor.test.csv) pokazują osiem przypadków z nazwanymi polami, które możesz rozszerzyć o własne.

Po zainstalowaniu zależności w `site` i przeglądarek Playwright uruchom poniższe polecenie z głównego katalogu repozytorium.

```sh
node demos/kurs20/check.cjs dist/kurs20.html
```

[Test](check.cjs) sprawdza decyzje WebAssembly, odczyt cytatu, zmianę ogłoszenia, zgodę na lekcję, cofanie, brak połączeń z siecią i układ od 320 do 1280 pikseli. Oprócz Chromium sprawdza Firefoksa, jeśli jego plik wykonywalny jest zainstalowany w Playwright.
